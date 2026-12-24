//! Level-0 live profiling for the live-stats record's optional `profile` block.
//!
//! Two host-only parts, both free of device calls:
//!
//! - [`Traffic`]: the engine's own byte model of one launch. Every graph node is charged the HBM
//!   bytes of the tensors it reads and writes (from the graph description's tensor sizes), split
//!   by data kind (weights / KV / recurrent state / activations) and by phase (verify trunk /
//!   drafts / readout / other), plus the FLOPs of its GEMMs. It is a model, not a hardware
//!   counter, and it never touches the graph or its fingerprint.
//! - [`StepTimeline`]: a rolling ~1 s window of decode launches timed on the host clock, turned
//!   into the `profile` JSON object (step time, launch-outstanding time, idle gap between
//!   launches, host split, modelled HBM GB/s by kind, modelled step split by phase) and the
//!   current request's prefill entry (running average and a ~1 s window of prefill tiles, both
//!   split by data kind).
//!
//! Timing basis: this engine synchronises every decode launch, so all times are host-clock
//! intervals around the launch. `dev_ms` is the time from entering the launch call until the
//! launch's tokens are on the host, which is an upper bound of the device time of the step (it
//! includes the token read-back); the gap is the host time from one launch's tokens to the next
//! launch call, a lower bound of the device's idle time between launches. The block says so in
//! its `timing_basis` field.
//!
//! A decode loop that keeps more than one launch in flight (enqueue-ahead speculative steps) sets
//! no launch marks. Its steps are timed by the interval between consecutive launches' tokens
//! reaching the host only ([`StepSample::marked`] is `false`): the block then carries `step_ms`,
//! the HBM flow and a split over `step_ms`, and leaves out `dev_ms`, `busy_pct`, the gaps and the
//! host split, which were not measured.

use std::cell::RefCell;
use std::collections::VecDeque;
use std::sync::Arc;
use std::time::{Duration, Instant};

use crate::card_meter::Counted;
use crate::synapse::graph::GraphBuilder;

/// Gaudi 2 HBM2E bandwidth reference, GB/s (vendor spec sheet figure recorded in the project's
/// hardware notes, evidence tier B). Used only as the scale of the dashboard's HBM flow chart.
pub const HBM_PEAK_GBPS: f64 = 2450.0;

/// Data kind of a tensor: what the bytes a launch moves are.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Kind {
    Weight = 0,
    Kv = 1,
    State = 2,
    Act = 3,
}

/// Phase of a node inside a step: what the launch spends its bytes on.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Phase {
    Verify = 0,
    Draft = 1,
    Readout = 2,
    Other = 3,
}

/// A weight table above this size read by a custom TPC kernel is indexed, not streamed, and is
/// charged [`INDEXED_TABLE_CHARGE`] bytes per launch (a deliberate cap, not a measurement).
const INDEXED_TABLE_MIN: f64 = 64.0 * 1024.0 * 1024.0;
const INDEXED_TABLE_CHARGE: f64 = 16.0 * 1024.0 * 1024.0;

pub const KIND_NAMES: [&str; 4] = ["weights", "kv", "state", "act"];
pub const PHASE_NAMES: [&str; 4] = ["verify", "drafts", "readout", "other"];

/// What a graph's passes look like, for the per-node byte rules.
#[derive(Debug, Clone, Copy)]
pub struct TrafficRules {
    /// Rows (token positions) one pass of the graph processes.
    pub rows: u64,
    /// Token positions held by one attention cache tensor of the graph (`chunk x chunks`);
    /// `0` charges a cache write at the tensor's full size.
    pub kv_positions: u64,
    /// Routed mixture-of-experts graphs: experts one row selects. A stacked expert tensor
    /// (`..EW12` / `..EW3`, expert axis last) is then charged for the experts `rows` rows are
    /// expected to touch ([`expected_expert_share`]). `0`: stacked tensors are charged in full.
    pub experts_per_row: u64,
}

/// Modelled HBM bytes and GEMM FLOPs of one launch of a graph.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Traffic {
    /// Bytes per launch (read + written), `[phase][kind]`.
    pub bytes: [[f64; 4]; 4],
    pub read: f64,
    pub written: f64,
    /// GEMM FLOPs per launch by phase.
    pub flops: [f64; 4],
    pub nodes: u64,
}

/// Share of a stack of `experts` experts that `rows` rows, each selecting `per_row` of them, are
/// expected to read: `1 - (1 - per_row / experts)^rows`, the expected number of distinct experts
/// under uniform routing over the stack size. Exact for one row (`per_row / experts`), never above
/// `rows x per_row / experts` or `1`. Real routing is skewed (rows of one prompt share experts),
/// so this is still an upper estimate of the experts a tile reads.
pub fn expected_expert_share(rows: f64, per_row: f64, experts: f64) -> f64 {
    if experts <= 0.0 || per_row >= experts {
        return 1.0;
    }
    let p = (per_row / experts).max(0.0);
    (1.0 - (1.0 - p).powf(rows.max(0.0))).min(rows * p).min(1.0)
}

fn has_layer_prefix(name: &str, c: char) -> bool {
    let mut it = name.chars();
    it.next() == Some(c) && it.next().is_some_and(|d| d.is_ascii_digit())
}

/// The name a node or tensor of a batched lane step has in its slot (`s{j}_<name>`, the slot's
/// own copy of a single-stream node or buffer): `<name>`; `None` for an unprefixed name.
pub fn slot_local(name: &str) -> Option<&str> {
    let rest = name.strip_prefix('s')?;
    let sep = rest.find('_')?;
    (sep > 0 && rest[..sep].bytes().all(|b| b.is_ascii_digit())).then(|| &rest[sep + 1..])
}

/// Default node-name rules: which phase of a step a node belongs to. A slot's node of a batched
/// lane step (`s{j}_<name>`) is in the phase of `<name>`.
pub fn phase_of(node_name: &str, guid: &str) -> Phase {
    let node_name = slot_local(node_name).unwrap_or(node_name);
    if node_name.contains("logits")
        || guid.contains("argmax")
        || guid.contains("samp_")
        || guid.contains("softcap")
        || guid.contains("mcap")
    {
        return Phase::Readout;
    }
    if node_name.starts_with("mtp_")
        || node_name.starts_with("draft_")
        || node_name.starts_with("c_")
        || node_name.starts_with("ctx_")
        || node_name.starts_with("blk_")
        || node_name.starts_with("df_")
        || node_name.starts_with("ds_")
        || node_name.starts_with("mc_")
        || node_name.starts_with("M_")
        || node_name == "next_ids"
        || has_layer_prefix(node_name, 'd')
        || has_layer_prefix(node_name, 'D')
    {
        return Phase::Draft;
    }
    if has_layer_prefix(node_name, 'L')
        || node_name.starts_with("L_")
        || node_name.starts_with("embed")
        || node_name.contains("final")
    {
        return Phase::Verify;
    }
    Phase::Other
}

/// Default tensor-name rules for caches and recurrent state; `is_weight` decides the rest.
pub fn kind_of(tensor_name: &str, is_weight: bool) -> Kind {
    if ["kcache", "vcache", "vscale", "kring", "vring"]
        .iter()
        .any(|s| tensor_name.ends_with(s))
    {
        return Kind::Kv;
    }
    // (`S_base`, `rp*`: the replay form's committed state and per-row update buffers)
    for s in [
        "S_in", "S_out", "S_ckpt", "cs_in", "cs_out", "cs_ckpt", "S_base", "_rpk_in", "_rpk_out",
        "_rpd_in", "_rpd_out", "_rpg_in", "_rpg_out",
    ] {
        if tensor_name.ends_with(s) {
            return Kind::State;
        }
    }
    if is_weight {
        Kind::Weight
    } else {
        Kind::Act
    }
}

impl Traffic {
    /// Charges every node of `gb` with the bytes it moves. `is_weight` says whether a tensor
    /// name is a weight or table of the model (engine-specific naming).
    ///
    /// Rules: a `reshape` moves nothing; a gather reads only the table rows it outputs; a RoPE
    /// table is read for the pass's rows; a slotted state ring is read one slot at a time and a
    /// checkpoint ring is written one slot per row; an attention cache update writes the pass's
    /// rows (a cache read is charged in full, because a decode step reads the whole bucket); a
    /// custom TPC gather kernel (`gaudium_*gather*`, e.g. a sparse attention's block gather) reads
    /// at most as many bytes of an attention cache as it writes into its largest output; a
    /// custom TPC kernel reading a weight table above 64 MiB is charged 16 MiB (it indexes rows);
    /// workspace intermediates are not counted.
    pub fn from_graph(
        gb: &GraphBuilder,
        rules: TrafficRules,
        is_weight: &dyn Fn(&str) -> bool,
    ) -> Self {
        Self::from_graph_kinds(gb, rules, &|name| kind_of(name, is_weight(name)))
    }

    /// [`Traffic::from_graph`] for an engine whose tensor names the default rules of
    /// [`kind_of`] do not cover: `kind_fn` gives the data kind of every persistent tensor (the byte
    /// rules then follow that kind: a [`Kind::Kv`] output is charged for the pass's rows).
    pub fn from_graph_kinds(
        gb: &GraphBuilder,
        rules: TrafficRules,
        kind_fn: &dyn Fn(&str) -> Kind,
    ) -> Self {
        Self::from_graph_positions(gb, rules, kind_fn, &|_, _| None)
    }

    /// [`Traffic::from_graph_kinds`] for a graph whose attention state tensors hold different
    /// numbers of positions (fixed rings beside chunked caches): `positions_fn(name, dims)` gives
    /// the positions one [`Kind::Kv`] output holds (`None`: `rules.kv_positions`), and its write
    /// is charged for the pass's rows out of those.
    pub fn from_graph_positions(
        gb: &GraphBuilder,
        rules: TrafficRules,
        kind_fn: &dyn Fn(&str) -> Kind,
        positions_fn: &dyn Fn(&str, &[u64]) -> Option<u64>,
    ) -> Self {
        let mut tr = Self::default();
        let rows = rules.rows.max(1) as f64;
        for node in gb.node_io_views() {
            if node.guid.starts_with("reshape") {
                continue;
            }
            tr.nodes += 1;
            let ph = phase_of(node.name, node.guid) as usize;
            let gather = node.guid.starts_with("gather");
            let custom_kernel = node.guid.starts_with("gaudium_");
            let custom_gather = custom_kernel && node.guid.contains("gather");
            let out0 = node.outputs.first().map_or(0, |t| t.bytes) as f64;
            let out_max = node.outputs.iter().map(|t| t.bytes).max().unwrap_or(0) as f64;
            let mut seen: Vec<usize> = Vec::with_capacity(node.inputs.len() + node.outputs.len());
            for (i, t) in node.inputs.iter().enumerate() {
                if !t.persistent || seen.contains(&t.id) {
                    continue;
                }
                seen.push(t.id);
                let mut by = t.bytes as f64;
                let mut expert_scaled = false;
                let last = t.dims.last().copied().unwrap_or(1).max(1) as f64;
                let is_routed_expert = rules.experts_per_row > 0
                    && ((t.dims.len() == 3
                        && ["EW12", "EW3", "EQ12", "EQ3", "ES12", "ES3"].iter().any(|k| t.name.ends_with(k)))
                        || (t.dims.len() == 2
                            && ["EW12_scale", "EW3_scale", "EW_int_sa"].iter().any(|k| t.name.ends_with(k)))
                        || (t.dims.len() == 4
                            && (t.name.ends_with("W13_c")
                                || t.name.ends_with("W13_s")
                                || t.name.ends_with("W2_c")
                                || t.name.ends_with("W2_s"))));
                if gather && i == 0 {
                    by = out0;
                } else if t.name.contains("rope") {
                    by = by * rows.min(last) / last;
                } else if is_routed_expert {
                    by *= expected_expert_share(rows, rules.experts_per_row as f64, last);
                    expert_scaled = true;
                } else if (t.name.ends_with("S_in") || t.name.ends_with("cs_in"))
                    && t.dims.len() >= 3
                    && last > 1.0
                {
                    by /= last;
                }
                let kind = kind_fn(t.name);
                if custom_gather && kind == Kind::Kv {
                    // the kernel copies the selected cache rows into its output, nothing more
                    by = by.min(out_max);
                }
                if !expert_scaled && kind == Kind::Weight && custom_kernel && by > INDEXED_TABLE_MIN {
                    // a TPC kernel indexes a large table (candidate rows, codes, scores): it
                    // does not stream it the way a GEMM streams a weight matrix
                    by = INDEXED_TABLE_CHARGE;
                }
                tr.bytes[ph][kind as usize] += by;
                tr.read += by;
            }
            for t in &node.outputs {
                if !t.persistent || seen.contains(&t.id) {
                    continue;
                }
                seen.push(t.id);
                let mut by = t.bytes as f64;
                let k = kind_fn(t.name);
                let kv_pos = if k == Kind::Kv {
                    positions_fn(t.name, t.dims).unwrap_or(rules.kv_positions)
                } else {
                    0
                };
                if kv_pos > 0 {
                    let pos = kv_pos as f64;
                    by = by * rows.min(pos) / pos;
                } else if (t.name.ends_with("S_ckpt") || t.name.ends_with("cs_ckpt"))
                    && t.dims.len() >= 3
                {
                    // a checkpoint ring takes one slot per verify row, not the whole ring
                    let slots = t.dims.last().copied().unwrap_or(1).max(1) as f64;
                    by = by * rows.min(slots) / slots;
                }
                tr.bytes[ph][k as usize] += by;
                tr.written += by;
            }
            if node.guid == "gemm" || node.guid == "batch_gemm" || node.guid.starts_with("fp8_gemm")
            {
                if let (Some(a), Some(o)) = (node.inputs.first(), node.outputs.first()) {
                    let out_elems: f64 = o.dims.iter().map(|&d| d as f64).product();
                    let shared = a.dims.first().copied().unwrap_or(1) as f64;
                    tr.flops[ph] += 2.0 * out_elems * shared;
                }
            }
        }
        tr
    }

    /// [`Traffic::from_graph_kinds`] for one launch of a batched lane step whose slots run
    /// `slot_rows` rows each, every slot over its own caches and states (`kv_positions` per cache
    /// tensor, as in a single stream's step): a slot's own tensors (cache and checkpoint writes)
    /// are charged for one slot's rows (the widest slot's), the shared weights for the rows of
    /// every slot together (a routed expert stack is read for the experts all those rows are
    /// expected to select; one shared RoPE table is read for all of them). The weights are
    /// streamed once per launch whatever the number of slots: that is what a batched step saves.
    pub fn from_batched_graph(
        gb: &GraphBuilder,
        slot_rows: &[u64],
        kv_positions: u64,
        experts_per_row: u64,
        kind_fn: &dyn Fn(&str) -> Kind,
    ) -> Self {
        Self::from_batched_graph_positions(gb, slot_rows, kv_positions, experts_per_row, kind_fn, &|_, _| None)
    }

    /// Batched traffic with per-tensor position counts for mixed sliding and global caches.
    pub(crate) fn from_batched_graph_positions(
        gb: &GraphBuilder,
        slot_rows: &[u64],
        kv_positions: u64,
        experts_per_row: u64,
        kind_fn: &dyn Fn(&str) -> Kind,
        positions_fn: &dyn Fn(&str, &[u64]) -> Option<u64>,
    ) -> Self {
        let widest = slot_rows.iter().copied().max().unwrap_or(1).max(1);
        let all: u64 = slot_rows.iter().sum::<u64>().max(1);
        let rules = |rows| TrafficRules {
            rows,
            kv_positions,
            experts_per_row,
        };
        let mut tr = Self::from_graph_positions(gb, rules(widest), kind_fn, positions_fn);
        if all != widest {
            // only the byte rules of weights depend on the rows of every slot
            let wide = Self::from_graph_positions(gb, rules(all), kind_fn, positions_fn);
            let w = Kind::Weight as usize;
            for p in 0..4 {
                let extra = wide.bytes[p][w] - tr.bytes[p][w];
                tr.bytes[p][w] = wide.bytes[p][w];
                tr.read += extra;
            }
        }
        tr
    }

    /// Adds `w` launches of `other`.
    pub fn add(&mut self, other: &Traffic, w: f64) {
        for p in 0..4 {
            for k in 0..4 {
                self.bytes[p][k] += w * other.bytes[p][k];
            }
            self.flops[p] += w * other.flops[p];
        }
        self.read += w * other.read;
        self.written += w * other.written;
        self.nodes += (w * other.nodes as f64) as u64;
    }

    pub fn total(&self) -> f64 {
        self.read + self.written
    }

    pub fn by_phase(&self, p: usize) -> f64 {
        self.bytes[p].iter().sum()
    }

    pub fn by_kind(&self, k: usize) -> f64 {
        self.bytes.iter().map(|row| row[k]).sum()
    }

    pub fn total_flops(&self) -> f64 {
        self.flops.iter().sum()
    }
}

/// One consumed decode launch, timed on the host clock.
#[derive(Debug, Clone)]
pub struct StepSample {
    /// Host time the launch's tokens reached the host, seconds on the reporter's clock.
    pub t_s: f64,
    /// Wall time since the previous launch's tokens (token inter-arrival time).
    pub wall_ms: f64,
    /// Launch call entered -> tokens on the host.
    pub dev_ms: f64,
    /// Previous launch's tokens on the host -> this launch call entered; `None` for the first.
    pub gap_ms: Option<f64>,
    /// Host work of the enqueue (here: the launch call).
    pub enqueue_us: f64,
    /// The launch call alone.
    pub launch_us: f64,
    /// Launch call returned -> tokens on the host.
    pub wait_ms: f64,
    /// Whether the launch call was marked (`dev_ms`, `gap_ms` and the host split are measured).
    /// `false`: only `wall_ms` is a measurement, the other timing fields are unused.
    pub marked: bool,
    /// `wall_ms` by [`Phase`], where the engine marks what it works on ([`part`]).
    pub parts: Option<[f64; 4]>,
    pub traffic: Option<Arc<Traffic>>,
}

/// Where the time of a decode step goes, on the host clock.
#[derive(Debug, Default)]
struct Parts {
    /// The running part, and since when.
    now: Option<(Phase, Instant)>,
    spent: [Duration; 4],
    marked: bool,
}

thread_local! {
    /// The step this thread runs. The thread that runs a card also reports its steps, so an
    /// engine marks what it works on without handing the reporter to every part of itself.
    static PARTS: RefCell<Parts> = RefCell::default();
}

/// This thread works on `part` of its step from now on.
pub(crate) fn part(part: Phase) {
    PARTS.with_borrow_mut(|p| p.mark(part, Instant::now()));
}

/// Does `work` as `part` of the step, then goes on with what this thread worked on before.
pub(crate) fn during<R>(part: Phase, work: impl FnOnce() -> R) -> R {
    let before = PARTS.with_borrow(|p| p.now.map_or(Phase::Other, |(before, _)| before));
    self::part(part);
    let done = work();
    self::part(before);
    done
}

/// `time` of what this thread marked as `from` was spent on `to`: two parts of one submission.
pub(crate) fn split(from: Phase, to: Phase, time: Duration) {
    PARTS.with_borrow_mut(|p| p.split(from, to, time, Instant::now()));
}

/// This thread's steps begin now.
pub(crate) fn begin_steps() {
    PARTS.set(Parts { now: Some((Phase::Other, Instant::now())), ..Parts::default() });
}

/// Whether this thread marked anything of the step it runs.
pub(crate) fn marked() -> bool {
    PARTS.with_borrow(|p| p.marked)
}

/// This thread's step ends now: its split in ms, unless nothing of it was marked.
pub(crate) fn end_step() -> Option<[f64; 4]> {
    PARTS.with_borrow_mut(|p| p.step(Instant::now()))
}

impl Parts {
    fn mark(&mut self, part: Phase, t: Instant) {
        if let Some((p, since)) = self.now {
            self.spent[p as usize] += t.saturating_duration_since(since);
            self.now = Some((part, t));
            self.marked = true;
        }
    }

    // TODO(rusty-bends-overhaul): moving time between parts keeps their sum.
    fn split(&mut self, from: Phase, to: Phase, time: Duration, t: Instant) {
        if let Some((p, _)) = self.now {
            self.mark(p, t);
        }
        let time = time.min(self.spent[from as usize]);
        self.spent[from as usize] -= time;
        self.spent[to as usize] += time;
    }

    // TODO(rusty-bends-overhaul): the parts of a step add up to the time since the step before.
    fn step(&mut self, t: Instant) -> Option<[f64; 4]> {
        let marked = self.marked;
        self.mark(Phase::Other, t);
        self.marked = false;
        let spent = std::mem::take(&mut self.spent);
        marked.then(|| spent.map(|s| s.as_secs_f64() * 1e3))
    }
}

const GAP_BINS: usize = 5;

fn gap_bin(ms: f64) -> usize {
    if ms < 0.01 {
        0
    } else if ms < 0.1 {
        1
    } else if ms < 1.0 {
        2
    } else if ms < 10.0 {
        3
    } else {
        4
    }
}

fn jnum(v: f64, prec: usize) -> String {
    if v.is_finite() {
        format!("{v:.prec$}")
    } else {
        "null".to_string()
    }
}

/// Span of the prefill window: the rate is taken over the tiles that finished in about the last
/// second (at least the last tile, however long it took).
const PF_WINDOW_S: f64 = 1.0;

/// Running totals of the prefill at one host time: `(t_s, bytes by kind, flops)`.
type PfMark = (f64, [f64; 4], f64);

/// Rolling window of decode launches plus the request's prefill totals.
#[derive(Debug, Default)]
pub struct StepTimeline {
    win: VecDeque<StepSample>,
    steps: u64,
    pf_ms: f64,
    pf_bytes: f64,
    pf_flops: f64,
    pf_launches: u64,
    /// Prefill bytes by data kind so far.
    pf_kind: [f64; 4],
    /// Running totals at each finished prefill tile, oldest first; the first is the reference
    /// mark at or before `PF_WINDOW_S` before the newest.
    pf_marks: VecDeque<PfMark>,
    /// What the card counted of the prompt and of the reply.
    counted: [Traced; 2],
    /// Whether it counts at all, and why not.
    counts: bool,
    uncounted: Option<String>,
    /// Steps, ms and split of all steps whose engine marked them.
    all: Option<(u64, f64, [f64; 4])>,
    /// The request has ended.
    over: bool,
    last_emit_s: Option<f64>,
    block: String,
}

/// The counts of a part of a request: all of them, and the newest window's.
#[derive(Debug, Default)]
struct Traced {
    all: Counted,
    newest: Option<Counted>,
}

impl Traced {
    fn add(&mut self, c: Counted) {
        self.all.add(&c);
        self.newest = Some(c);
    }
}

const COUNTED: &str = "counted at two of the card's twelve memory controllers, which share it evenly";
const NOT_YET: &str = "the first count ends 0.1 s after the first token";

/// The `hbm` object of counted traffic.
fn counted_hbm(c: &Counted, of_reply: bool) -> String {
    let rate = |bytes: f64| jnum(bytes / c.secs / 1e9, 1);
    let what = if !of_reply {
        format!("\"tiles\":{}", c.tiles)
    } else if c.tiles == 0 && c.steps > 0 {
        format!("\"gb_per_step\":{}", jnum(c.bytes() / c.steps as f64 / 1e9, 4))
    } else {
        // a window that also read prompt rows does not say what a step moves
        "\"gb_per_step\":null".into()
    };
    format!(
        "{{\"gbps\":{},\"read_gbps\":{},\"write_gbps\":{},{what},\"window_ms\":{},\"peak_gbps\":{}}}",
        rate(c.bytes()),
        rate(c.read),
        rate(c.written),
        jnum(c.secs * 1e3, 1),
        jnum(HBM_PEAK_GBPS, 0),
    )
}

impl StepTimeline {
    /// A request begins. (Whether its card counts is not the request's.)
    pub fn reset(&mut self) {
        *self = Self { counts: self.counts, uncounted: self.uncounted.take(), ..Self::default() };
    }

    /// Whether the card counts, or says why it does not.
    pub(crate) fn counts(&self) -> bool {
        self.counts
    }

    pub fn steps(&self) -> u64 {
        self.steps
    }

    /// Adds `launches` prefill launches moving `traffic` in total, finished at host time `t_s`
    /// (seconds on the reporter's clock). `t0_s` is when the request's prefill began: the window
    /// measures its first tile from there.
    pub fn prefill_launches(&mut self, traffic: &Traffic, launches: u64, t_s: f64, t0_s: f64) {
        if self.pf_marks.is_empty() {
            self.pf_marks.push_back((t0_s.min(t_s), [0.0; 4], 0.0));
        }
        self.pf_bytes += traffic.total();
        self.pf_flops += traffic.total_flops();
        self.pf_launches += launches;
        for (k, slot) in self.pf_kind.iter_mut().enumerate() {
            *slot += traffic.by_kind(k);
        }
        self.pf_marks.push_back((t_s, self.pf_kind, self.pf_flops));
        while self.pf_marks.len() > 2 && self.pf_marks[1].0 <= t_s - PF_WINDOW_S {
            self.pf_marks.pop_front();
        }
    }

    /// Updates the running prefill entry: `ms` since the request began.
    pub fn prefill_running(&mut self, ms: f64) {
        self.pf_ms = ms;
    }

    /// Closes the prefill entry: `ms` is the request's time to first token.
    pub fn prefill_done(&mut self, ms: f64) {
        self.pf_ms = ms;
        self.last_emit_s = None;
    }

    pub fn add(&mut self, s: StepSample) {
        let t = s.t_s;
        self.steps += 1;
        if let Some(p) = &s.parts {
            let (n, ms, all) = self.all.get_or_insert_default();
            *n += 1;
            *ms += s.wall_ms;
            all.iter_mut().zip(p).for_each(|(slot, ms)| *slot += ms);
        }
        self.win.push_back(s);
        while self.win.len() > 2 && self.win.front().is_some_and(|f| f.t_s < t - 1.0) {
            self.win.pop_front();
        }
    }

    /// What the card counted since the last call, of the prompt or of the reply.
    pub(crate) fn counted(&mut self, of_reply: bool, c: Counted) {
        self.counted[usize::from(of_reply)].add(c);
        self.last_emit_s = None;
    }

    /// This request's card counts, or `why` it does not.
    pub(crate) fn counting(&mut self, why: Option<&str>) {
        self.counts = true;
        self.uncounted = why.map(str::to_string);
    }

    /// The request has ended: the block describes all of its reply from now on.
    pub fn finish(&mut self) {
        self.over = true;
        self.last_emit_s = None;
    }

    /// The `profile` JSON object over the window; rebuilt at most every 0.5 s.
    pub fn block(&mut self, now_s: f64, phase: &str) -> &str {
        self.refresh(now_s, phase);
        &self.block
    }

    /// Makes the next `refresh` rebuild the block whatever its age.
    pub fn invalidate(&mut self) {
        self.last_emit_s = None;
    }

    /// The block as last built (empty before the first `refresh`).
    pub fn block_str(&self) -> &str {
        &self.block
    }

    /// Rebuilds the block when it is at least 0.5 s old; returns whether it was rebuilt.
    pub fn refresh(&mut self, now_s: f64, phase: &str) -> bool {
        if let Some(last) = self.last_emit_s {
            if now_s - last < 0.5 && !self.block.is_empty() {
                return false;
            }
        }
        self.last_emit_s = Some(now_s);
        let mut j = format!("{{\"level\":0,\"phase\":\"{phase}\"");
        self.push_steps(&mut j);
        // TODO(rusty-bends-overhaul): where a card counts, no step's time stands without its traffic
        // or the reason why that is missing.
        let not_yet = (self.counts && self.steps > 0).then_some(NOT_YET);
        if let (None, Some(why)) = (self.newest(true), self.uncounted.as_deref().or(not_yet)) {
            j.push_str(&format!(",\"hbm_why\":{}", crate::json::quote_json(why)));
        }
        if self.pf_ms > 0.0 {
            self.push_prefill(&mut j);
        }
        j.push('}');
        self.block = j;
        true
    }

    /// What the card counted, as the block shows it: the newest window, or all of an ended request.
    fn newest(&self, of_reply: bool) -> Option<Counted> {
        let t = &self.counted[usize::from(of_reply)];
        if self.over { t.newest.map(|_| t.all) } else { t.newest }
    }

    /// The decode steps of the window: their time, the HBM flow and the split by phase.
    fn push_steps(&self, j: &mut String) {
        let (mut dev, mut wall, mut by, mut fl) = (0.0f64, 0.0f64, 0.0f64, 0.0f64);
        let (mut enq, mut lau, mut wai) = (0.0f64, 0.0f64, 0.0f64);
        let (mut gap, mut gmax) = (0.0f64, 0.0f64);
        let (mut n, mut gn, mut nm, mut np) = (0u64, 0u64, 0u64, 0u64);
        let mut hist = [0u64; GAP_BINS];
        let mut ph = [0.0f64; 4];
        let mut own = [0.0f64; 4];
        let mut kb = [0.0f64; 4];
        for s in &self.win {
            if s.wall_ms <= 0.0 {
                continue;
            }
            n += 1;
            wall += s.wall_ms;
            if s.marked {
                nm += 1;
                dev += s.dev_ms;
                enq += s.enqueue_us;
                lau += s.launch_us;
                wai += s.wait_ms;
                if let Some(g) = s.gap_ms {
                    gap += g;
                    gmax = gmax.max(g);
                    gn += 1;
                    hist[gap_bin(g)] += 1;
                }
            }
            if let Some(p) = &s.parts {
                np += 1;
                own.iter_mut().zip(p).for_each(|(slot, ms)| *slot += ms);
            }
            if let Some(tr) = &s.traffic {
                let tb = tr.total().max(1.0);
                by += tr.total();
                fl += tr.total_flops();
                // a marked launch is split over its launch-outstanding time, an unmarked one
                // over the interval between token arrivals (the only time measured for it)
                let over = if s.marked { s.dev_ms } else { s.wall_ms };
                for (p, slot) in ph.iter_mut().enumerate() {
                    *slot += over * tr.by_phase(p) / tb;
                }
                for (k, slot) in kb.iter_mut().enumerate() {
                    *slot += tr.by_kind(k);
                }
            }
        }
        // device timing is reported only when every launch of the window was marked
        let timed = n > 0 && nm == n;
        // the split the engine marked itself; an ended request's block is about all of its steps
        let split = n > 0 && np == n;
        if let (true, Some((steps, ms, parts))) = (split && self.over, &self.all) {
            (n, wall, own) = (*steps, *ms, *parts);
        }
        if n == 0 || wall <= 0.0 {
            return;
        }
        let nf = n as f64;
        j.push_str(&format!(
            ",\"window_steps\":{n},\"step_ms\":{}",
            jnum(wall / nf, 3)
        ));
        if split {
            dev = own[Phase::Verify as usize] + own[Phase::Draft as usize];
        }
        if timed || split {
            let busy = (dev / wall).min(1.0);
            j.push_str(&format!(
                ",\"dev_ms\":{},\"busy_pct\":{},\"idle_pct\":{}",
                jnum(dev / nf, 3),
                jnum(100.0 * busy, 2),
                jnum(100.0 * (1.0 - busy), 2),
            ));
        }
        if timed {
            j.push_str(&format!(
                ",\"gap_ms_mean\":{},\"gap_ms_max\":{},\"gap_hist\":[{},{},{},{},{}]",
                jnum(if gn > 0 { gap / gn as f64 } else { 0.0 }, 4),
                jnum(gmax, 4),
                hist[0],
                hist[1],
                hist[2],
                hist[3],
                hist[4],
            ));
            j.push_str(&format!(
                ",\"host\":{{\"enqueue_us\":{},\"launch_us\":{},\"wait_ms\":{}}}",
                jnum(enq / nf, 1),
                jnum(lau / nf, 1),
                jnum(wai / nf, 3),
            ));
        }
        let wall_s = wall / 1e3;
        if let Some(c) = self.newest(true) {
            j.push_str(&format!(",\"hbm\":{},\"hbm_basis\":\"{COUNTED}\"", counted_hbm(&c, true)));
        } else if by > 0.0 {
            j.push_str(&format!(
                ",\"hbm\":{{\"gbps\":{},\"gb_per_step\":{}",
                jnum(by / wall_s / 1e9, 1),
                jnum(by / nf / 1e9, 4),
            ));
            if timed && dev > 0.0 {
                j.push_str(&format!(
                    ",\"gbps_busy\":{}",
                    jnum(by / (dev / 1e3) / 1e9, 1)
                ));
            }
            for (k, name) in KIND_NAMES.iter().enumerate() {
                j.push_str(&format!(
                    ",\"{name}_gbps\":{}",
                    jnum(kb[k] / wall_s / 1e9, 1)
                ));
            }
            j.push_str(&format!(",\"peak_gbps\":{}}}", jnum(HBM_PEAK_GBPS, 0)));
        }
        if by > 0.0 {
            j.push_str(&format!(",\"tflops\":{}", jnum(fl / wall_s / 1e12, 2)));
        }
        if split || by > 0.0 {
            j.push_str(",\"split_ms\":{");
            for (p, name) in PHASE_NAMES.iter().enumerate() {
                if p > 0 {
                    j.push(',');
                }
                let ms = if split { own[p] } else { ph[p] };
                j.push_str(&format!("\"{name}\":{}", jnum(ms / nf, 3)));
            }
            j.push_str(if split {
                "},\"split_basis\":\"host clock: the time the host waited for the model's programs \
                 (verify) and the drafter's (drafts), the time it took to choose the tokens \
                 (readout) and everything else (other: uploads, prompts of other requests)\""
            } else if timed {
                "},\"split_basis\":\"dev_ms x share of the step's modelled HBM bytes\""
            } else {
                "},\"split_basis\":\"step_ms x share of the step's modelled HBM bytes \
                 (device time not measured for these launches)\""
            });
        }
        j.push_str(if split {
            ",\"timing_basis\":\"host clock: step_ms = interval between the ends of consecutive \
             steps, dev_ms = its part in which the host waited for the card's programs (upper \
             bound of device time)\""
        } else if timed {
            ",\"timing_basis\":\"host clock: dev_ms = launch call entered to tokens on the \
             host (upper bound of device time), gap = tokens on the host to the next launch \
             call\""
        } else {
            ",\"timing_basis\":\"host clock: step_ms = interval between consecutive \
             launches' tokens reaching the host; the launch calls are not marked, so device \
             time, idle gaps and the host split are not reported\""
        });
    }

    /// The request's prompt: the running average of its traffic and the newest window's.
    fn push_prefill(&self, j: &mut String) {
        let counted = &self.counted[0];
        if let Some(c) = &counted.newest {
            let all = &counted.all;
            j.push_str(&format!(
                ",\"prefill\":{{\"ms\":{},\"gb\":{},\"gbps\":{},\"launches\":{},\"basis\":\"{COUNTED}\",\"hbm\":{}}}",
                jnum(self.pf_ms, 1),
                jnum(all.bytes() / 1e9, 3),
                jnum(all.bytes() / all.secs / 1e9, 1),
                all.tiles,
                counted_hbm(c, false),
            ));
            return;
        }
        if self.counts && self.pf_launches == 0 {
            return;
        }
        let s = self.pf_ms / 1e3;
        j.push_str(&format!(
            ",\"prefill\":{{\"ms\":{},\"gb\":{},\"gbps\":{},\"tflops\":{},\"launches\":{}",
            jnum(self.pf_ms, 1),
            jnum(self.pf_bytes / 1e9, 3),
            jnum(self.pf_bytes / s / 1e9, 1),
            jnum(self.pf_flops / s / 1e12, 2),
            self.pf_launches,
        ));
        if self.pf_bytes > 0.0 {
            // running average by data kind (sums to `gbps`)
            for (k, name) in KIND_NAMES.iter().enumerate() {
                j.push_str(&format!(
                    ",\"{name}_gbps\":{}",
                    jnum(self.pf_kind[k] / s / 1e9, 1)
                ));
            }
        }
        if let (Some(a), Some(b)) = (self.pf_marks.front(), self.pf_marks.back()) {
            let dt = b.0 - a.0;
            if self.pf_marks.len() >= 2 && dt > 0.0 {
                // the tiles that finished in about the last second
                let kb: [f64; 4] = std::array::from_fn(|k| b.1[k] - a.1[k]);
                let tot: f64 = kb.iter().sum();
                j.push_str(&format!(
                    ",\"hbm\":{{\"gbps\":{},\"window_ms\":{},\"tiles\":{}",
                    jnum(tot / dt / 1e9, 1),
                    jnum(dt * 1e3, 1),
                    self.pf_marks.len() - 1,
                ));
                for (k, name) in KIND_NAMES.iter().enumerate() {
                    j.push_str(&format!(",\"{name}_gbps\":{}", jnum(kb[k] / dt / 1e9, 1)));
                }
                j.push_str(&format!(
                    ",\"tflops\":{},\"peak_gbps\":{}}}",
                    jnum((b.2 - a.2) / dt / 1e12, 2),
                    jnum(HBM_PEAK_GBPS, 0)
                ));
            }
        }
        j.push('}');
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::json;
    use crate::synapse::ffi::SynDataType;

    fn tiny_graph(t: u64, positions: u64) -> GraphBuilder {
        let mut gb = GraphBuilder::new("g_test");
        let table = gb.add_persistent_tensor("embed_table", SynDataType::Bf16, &[8, 100]);
        let ids = gb.add_persistent_tensor("ids", SynDataType::Int32, &[t]);
        let x0 = gb.add_persistent_tensor("x0", SynDataType::Bf16, &[8, t]);
        gb.op_gather_bf16("embed", table, ids, x0, 1);
        let w = gb.add_persistent_tensor("L0_W_k", SynDataType::Bf16, &[8, 16]);
        let k = gb.add_persistent_tensor("L0_k", SynDataType::Bf16, &[16, t]);
        gb.op_gemm("L0_k_gemm", x0, w, k, false, true);
        let cache = gb.add_persistent_tensor("L0_kcache", SynDataType::Bf16, &[16, positions, 1]);
        gb.add_node("gaudium_attn_prep", "L0_attn_prep", &[k], &[cache], &[]);
        let scratch = gb.add_intermediate("L0_tmp", SynDataType::Bf16, &[16, t]);
        gb.op_reshape("L0_rs", k, scratch);
        let lm = gb.add_persistent_tensor("W_lm", SynDataType::Bf16, &[16, 100]);
        let logits = gb.add_persistent_tensor("logits", SynDataType::Bf16, &[100, t]);
        gb.op_gemm("logits_gemm", k, lm, logits, false, true);
        gb
    }

    fn is_w(n: &str) -> bool {
        matches!(n, "embed_table" | "L0_W_k" | "W_lm")
    }

    #[test]
    fn traffic_charges_nodes_by_kind_and_phase() {
        let t = 2u64;
        let gb = tiny_graph(t, 64);
        let tr = Traffic::from_graph(
            &gb,
            TrafficRules {
                rows: t,
                kv_positions: 64,
                experts_per_row: 0,
            },
            &is_w,
        );
        // reshape is not a node of the model
        assert_eq!(tr.nodes, 4);
        // gather reads only the rows it outputs (8 x T x 2 B), not the 1.6 kB table
        let gather_rd = (8 * t * 2) as f64;
        // weights: gathered rows + W_k (8 x 16 x 2) in verify, W_lm (16 x 100 x 2) in readout
        assert_eq!(
            tr.bytes[Phase::Verify as usize][Kind::Weight as usize],
            gather_rd + 256.0
        );
        assert_eq!(
            tr.bytes[Phase::Readout as usize][Kind::Weight as usize],
            3200.0
        );
        // a cache update writes the pass's rows: 16 x 64 x 2 B x T / 64
        assert_eq!(tr.by_kind(Kind::Kv as usize), (16 * 2 * t) as f64);
        assert_eq!(tr.by_kind(Kind::State as usize), 0.0);
        assert!((tr.total() - (tr.read + tr.written)).abs() < 1e-9);
        let sum: f64 = (0..4).map(|k| tr.by_kind(k)).sum();
        assert!((sum - tr.total()).abs() < 1e-9);
        // GEMM FLOPs = 2 x output elements x shared dimension
        assert_eq!(
            tr.flops[Phase::Verify as usize],
            2.0 * (16 * t) as f64 * 8.0
        );
        assert_eq!(
            tr.flops[Phase::Readout as usize],
            2.0 * (100 * t) as f64 * 16.0
        );
    }

    #[test]
    fn name_rules_classify_phases_and_kinds() {
        assert_eq!(phase_of("L12_qk", "batch_gemm"), Phase::Verify);
        assert_eq!(phase_of("L_attn_prep", "gaudium_attn_prep"), Phase::Verify);
        assert_eq!(phase_of("logits_gemm", "gemm"), Phase::Readout);
        assert_eq!(phase_of("argmax", "argmax_fwd_bf16"), Phase::Readout);
        assert_eq!(phase_of("mtp_L0_gate_gemm", "gemm"), Phase::Draft);
        assert_eq!(phase_of("d3_qk", "batch_gemm"), Phase::Draft);
        assert_eq!(phase_of("copy_ids", "memcpy"), Phase::Other);
        // a batched lane step's slot nodes take the phase of their single-stream name
        assert_eq!(phase_of("s1_L12_qk", "batch_gemm"), Phase::Verify);
        assert_eq!(phase_of("s0_df_attn", "gemm"), Phase::Draft);
        assert_eq!(slot_local("s12_L0_kcache"), Some("L0_kcache"));
        assert_eq!(slot_local("samp_f"), None);
        assert_eq!(slot_local("s_x"), None);
        assert_eq!(slot_local("sa1_x"), None);
        assert_eq!(kind_of("L3_vcache", false), Kind::Kv);
        assert_eq!(kind_of("L3_kring", false), Kind::Kv);
        assert_eq!(kind_of("L3_S_out", false), Kind::State);
        assert_eq!(kind_of("L3_cs_ckpt", false), Kind::State);
        assert_eq!(kind_of("L3_W_up", true), Kind::Weight);
        assert_eq!(kind_of("L3_act", false), Kind::Act);
    }

    #[test]
    fn timeline_block_reports_window_rates_and_prefill() {
        let gb = tiny_graph(1, 64);
        let tr = Arc::new(Traffic::from_graph(
            &gb,
            TrafficRules {
                rows: 1,
                kv_positions: 64,
                experts_per_row: 0,
            },
            &is_w,
        ));
        let mut tl = StepTimeline::default();
        let mut pf = Traffic::default();
        pf.add(&tr, 10.0);
        tl.prefill_launches(&pf, 10, 9.8, 9.6);
        tl.prefill_done(200.0);
        for i in 0..20u32 {
            tl.add(StepSample {
                t_s: 10.0 + f64::from(i) * 0.010,
                wall_ms: 10.0,
                dev_ms: 9.0,
                gap_ms: if i == 0 { None } else { Some(1.0) },
                enqueue_us: 50.0,
                launch_us: 40.0,
                wait_ms: 8.9,
                marked: true,
                parts: None,
                traffic: Some(Arc::clone(&tr)),
            });
        }
        let v = json::parse_json(tl.block(10.2, "decode")).expect("valid profile JSON");
        let f = |k: &str| v.get(k).and_then(|x| x.as_f64()).unwrap();
        assert_eq!(v.get("window_steps").and_then(|x| x.as_u64()), Some(20));
        assert!((f("step_ms") - 10.0).abs() < 1e-6);
        assert!((f("dev_ms") - 9.0).abs() < 1e-6);
        assert!((f("busy_pct") - 90.0).abs() < 1e-6);
        assert!((f("idle_pct") - 10.0).abs() < 1e-6);
        assert!((f("gap_ms_mean") - 1.0).abs() < 1e-6);
        let hbm = v.get("hbm").unwrap();
        let gbps = hbm.get("gbps").and_then(|x| x.as_f64()).unwrap();
        // bytes per step / 10 ms wall, in GB/s (1 decimal in the record)
        assert!((gbps - tr.total() / 0.010 / 1e9).abs() < 0.06);
        let split = v.get("split_ms").unwrap();
        let s: f64 = PHASE_NAMES
            .iter()
            .map(|p| split.get(p).and_then(|x| x.as_f64()).unwrap())
            .sum();
        assert!((s - 9.0).abs() < 0.01, "split sums to dev_ms, got {s}");
        let p = v.get("prefill").unwrap();
        assert_eq!(p.get("launches").and_then(|x| x.as_u64()), Some(10));
        assert!((p.get("ms").and_then(|x| x.as_f64()).unwrap() - 200.0).abs() < 1e-6);
        assert!(v.get("timing_basis").and_then(|x| x.as_str()).is_some());
    }

    #[test]
    fn unmarked_launches_report_step_time_and_flow_but_no_device_timing() {
        let gb = tiny_graph(1, 64);
        let tr = Arc::new(Traffic::from_graph(
            &gb,
            TrafficRules {
                rows: 1,
                kv_positions: 64,
                experts_per_row: 0,
            },
            &is_w,
        ));
        let mut tl = StepTimeline::default();
        for i in 0..10u32 {
            tl.add(StepSample {
                t_s: 5.0 + f64::from(i) * 0.030,
                wall_ms: 30.0,
                dev_ms: 0.0,
                gap_ms: None,
                enqueue_us: 0.0,
                launch_us: 0.0,
                wait_ms: 0.0,
                marked: false,
                parts: None,
                traffic: Some(Arc::clone(&tr)),
            });
        }
        let v = json::parse_json(tl.block(5.3, "decode")).expect("valid profile JSON");
        assert!((v.get("step_ms").and_then(|x| x.as_f64()).unwrap() - 30.0).abs() < 1e-6);
        for absent in [
            "dev_ms",
            "busy_pct",
            "idle_pct",
            "gap_ms_mean",
            "gap_hist",
            "host",
        ] {
            assert!(v.get(absent).is_none(), "{absent} was not measured");
        }
        let hbm = v.get("hbm").unwrap();
        assert!(hbm.get("gbps_busy").is_none());
        let gbps = hbm.get("gbps").and_then(|x| x.as_f64()).unwrap();
        assert!((gbps - tr.total() / 0.030 / 1e9).abs() < 0.06);
        let split = v.get("split_ms").unwrap();
        let s: f64 = PHASE_NAMES
            .iter()
            .map(|p| split.get(p).and_then(|x| x.as_f64()).unwrap())
            .sum();
        assert!((s - 30.0).abs() < 0.01, "split sums to step_ms, got {s}");
        assert!(v
            .get("split_basis")
            .and_then(|x| x.as_str())
            .unwrap()
            .starts_with("step_ms"));
    }

    #[test]
    fn checkpoint_rings_are_charged_one_slot_per_row() {
        let mut gb = GraphBuilder::new("g_ckpt");
        let x = gb.add_persistent_tensor("L0_x", SynDataType::Bf16, &[8, 4]);
        let s_in = gb.add_persistent_tensor("L0_S_in", SynDataType::Float, &[8, 8, 16]);
        let ck = gb.add_persistent_tensor("L0_S_ckpt", SynDataType::Float, &[8, 8, 16]);
        gb.add_node("gaudium_gdn_f32", "L0_gdn", &[x, s_in], &[ck], &[]);
        let tr = Traffic::from_graph(
            &gb,
            TrafficRules {
                rows: 4,
                kv_positions: 64,
                experts_per_row: 0,
            },
            &|_| false,
        );
        let slot = (8 * 8 * 4) as f64;
        // one slot read, four of sixteen slots written
        assert_eq!(tr.by_kind(Kind::State as usize), slot + 4.0 * slot);
    }

    #[test]
    fn routed_expert_stacks_are_charged_for_the_selected_experts() {
        let mut gb = GraphBuilder::new("g_moe");
        let st = gb.add_persistent_tensor("L0_EW3", SynDataType::Bf16, &[4, 8, 16]);
        let part = gb.add_intermediate("L0_EW3_p0", SynDataType::Bf16, &[4, 8, 16]);
        gb.add_node("split", "L0_EW3_split", &[st], &[part], &[]);
        let rules = |rows, experts_per_row| TrafficRules {
            rows,
            kv_positions: 64,
            experts_per_row,
        };
        let full = (4 * 8 * 16 * 2) as f64;
        let w =
            |r: TrafficRules| Traffic::from_graph(&gb, r, &|_| true).by_kind(Kind::Weight as usize);
        assert_eq!(w(rules(1, 0)), full);
        assert_eq!(w(rules(1, 4)), full / 4.0, "4 of 16 experts for one row");
        // 8 rows x 4 of 16: 1 - (3/4)^8 of the stack expected, never more than the stack
        let eight = w(rules(8, 4));
        assert!((eight / full - (1.0 - 0.75f64.powi(8))).abs() < 1e-9, "{eight}");
        assert!(w(rules(64, 4)) <= full);
        // the expected share grows with the rows, stays within rows x per-row, and reaches 1
        // only when a row selects them all
        let mut prev = 0.0;
        for rows in [1.0, 2.0, 7.0, 64.0, 2048.0] {
            let s = expected_expert_share(rows, 8.0, 256.0);
            assert!(s > prev && s <= (rows * 8.0 / 256.0).min(1.0) + 1e-12, "{rows}: {s}");
            prev = s;
        }
        assert_eq!(expected_expert_share(3.0, 16.0, 16.0), 1.0);
    }

    #[test]
    fn a_custom_gather_reads_only_the_cache_rows_it_copies() {
        let mut gb = GraphBuilder::new("g_gather");
        // a 64-chunk cache, of which the kernel gathers 2 x 128 positions per row for 4 rows
        let k = gb.add_persistent_tensor("L_kcache", SynDataType::Bf16, &[256, 4096, 64]);
        let v = gb.add_persistent_tensor("L_vcache", SynDataType::Bf16, &[256, 4096, 64]);
        let sel = gb.add_persistent_tensor("L_qbm", SynDataType::Int32, &[64, 4]);
        let kg = gb.add_intermediate("L_kg", SynDataType::Bf16, &[256, 256, 4]);
        let vg = gb.add_intermediate("L_vg", SynDataType::Bf16, &[256, 256, 4]);
        gb.add_node("gaudium_qsa_gather", "L_qsa_gather", &[k, v, sel], &[kg, vg], &[]);
        let r = TrafficRules {
            rows: 4,
            kv_positions: 4096 * 64,
            experts_per_row: 0,
        };
        let tr = Traffic::from_graph(&gb, r, &|_| false);
        assert_eq!(tr.by_kind(Kind::Kv as usize), 2.0 * (256 * 256 * 4 * 2) as f64);
        // a cache smaller than the gather's output is charged at its own size
        let mut small = GraphBuilder::new("g_gather_small");
        let k = small.add_persistent_tensor("L_kcache", SynDataType::Bf16, &[256, 64, 1]);
        let kg = small.add_intermediate("L_kg", SynDataType::Bf16, &[256, 256, 4]);
        small.add_node("gaudium_qsa_gather", "L_qsa_gather", &[k], &[kg], &[]);
        let tr = Traffic::from_graph(&small, r, &|_| false);
        assert_eq!(tr.by_kind(Kind::Kv as usize), (256 * 64 * 2) as f64);
    }

    fn kind_traffic(w: f64, kv: f64) -> Traffic {
        let mut tr = Traffic::default();
        tr.bytes[Phase::Verify as usize][Kind::Weight as usize] = w;
        tr.bytes[Phase::Verify as usize][Kind::Kv as usize] = kv;
        tr.read = w + kv;
        tr
    }

    #[test]
    fn prefill_entry_reports_a_one_second_window_and_the_running_average_by_kind() {
        let mut tl = StepTimeline::default();
        // request at t = 10 s; tiles of 60 GB weights + 2 GB KV every 50 ms from 10.1 s
        let tile = kind_traffic(60e9, 2e9);
        let mut t = 10.1;
        for _ in 0..40 {
            tl.prefill_launches(&tile, 43, t, 10.0);
            t += 0.05;
        }
        let now = t - 0.05;
        tl.prefill_running((now - 10.0) * 1e3);
        let v = json::parse_json(tl.block(now, "prefill")).unwrap();
        let p = v.get("prefill").unwrap();
        let f = |o: &json::JsonValue, k: &str| o.get(k).and_then(|x| x.as_f64()).unwrap();
        // the running average includes the first 100 ms before the first tile
        let avg = 40.0 * 62.0 / (now - 10.0);
        assert!((f(p, "gbps") - avg).abs() < 0.1, "{} vs {avg}", f(p, "gbps"));
        let kinds: f64 = KIND_NAMES.iter().map(|k| f(p, &format!("{k}_gbps"))).sum();
        assert!((kinds - f(p, "gbps")).abs() < 0.3);
        // the window: the tiles of about the last second, at 62 GB / 50 ms
        let h = p.get("hbm").unwrap();
        assert!((f(h, "gbps") - 1240.0).abs() < 0.1, "{}", f(h, "gbps"));
        assert!((f(h, "weights_gbps") - 1200.0).abs() < 0.1);
        assert!((f(h, "kv_gbps") - 40.0).abs() < 0.1);
        assert_eq!(f(h, "state_gbps"), 0.0);
        let w = f(h, "window_ms");
        assert!((1000.0..1100.0).contains(&w), "window {w} ms");
        assert_eq!(f(h, "peak_gbps"), HBM_PEAK_GBPS);
        // a tile longer than the window: the rate is that tile's alone
        let mut slow = StepTimeline::default();
        slow.prefill_launches(&tile, 43, 3.0, 0.0);
        slow.prefill_launches(&kind_traffic(30e9, 0.0), 43, 13.0, 0.0);
        slow.prefill_running(13e3);
        let v = json::parse_json(slow.block(13.0, "prefill")).unwrap();
        let h = v.get("prefill").unwrap().get("hbm").unwrap();
        assert!((f(h, "gbps") - 3.0).abs() < 1e-9);
        assert!((f(h, "window_ms") - 10_000.0).abs() < 1e-6);
        assert_eq!(f(h, "tiles"), 1.0);
    }

    #[test]
    fn a_table_indexed_by_a_custom_kernel_is_capped_and_a_gemm_streams_it() {
        let mut gb = GraphBuilder::new("g_tab");
        // 5120 x 16384 BF16 = 160 MiB
        let w = gb.add_persistent_tensor("W_lm", SynDataType::Bf16, &[5120, 16384]);
        let x = gb.add_persistent_tensor("blk_x", SynDataType::Bf16, &[5120, 1]);
        let cand = gb.add_persistent_tensor("blk_cand", SynDataType::Int32, &[16, 1]);
        gb.add_node("gaudium_ds_base", "blk_base_k", &[x, w], &[cand], &[]);
        let r = TrafficRules {
            rows: 1,
            kv_positions: 64,
            experts_per_row: 0,
        };
        let tr = Traffic::from_graph(&gb, r, &|n| n == "W_lm");
        assert_eq!(tr.by_kind(Kind::Weight as usize), 16.0 * 1024.0 * 1024.0);
        let y = gb.add_persistent_tensor("blk_logits", SynDataType::Bf16, &[16384, 1]);
        gb.op_gemm("blk_logits_gemm", x, w, y, false, true);
        let tr2 = Traffic::from_graph(&gb, r, &|n| n == "W_lm");
        let full = (5120u64 * 16384 * 2) as f64;
        assert_eq!(
            tr2.by_kind(Kind::Weight as usize),
            16.0 * 1024.0 * 1024.0 + full
        );
    }

    #[test]
    fn drafter_nodes_count_as_drafts() {
        for n in [
            "ctx_f_gemm",
            "blk_walk",
            "D3_qk",
            "df_ids",
            "next_ids",
            "ds_cb",
            "M_qg_gemm",
        ] {
            assert_eq!(phase_of(n, "gemm"), Phase::Draft, "{n}");
        }
        assert_eq!(phase_of("blk_logits_gemm", "gemm"), Phase::Readout);
        assert_eq!(phase_of("accept", "gaudium_accept_t"), Phase::Other);
    }

    #[test]
    fn timeline_without_traffic_keeps_timing_and_omits_the_byte_model() {
        let mut tl = StepTimeline::default();
        for i in 0..3u32 {
            tl.add(StepSample {
                t_s: f64::from(i) * 0.02,
                wall_ms: 20.0,
                dev_ms: 19.0,
                gap_ms: Some(0.5),
                enqueue_us: 30.0,
                launch_us: 30.0,
                wait_ms: 18.9,
                marked: true,
                parts: None,
                traffic: None,
            });
        }
        let v = json::parse_json(tl.block(1.0, "decode")).unwrap();
        assert!(v.get("busy_pct").is_some());
        assert!(v.get("hbm").is_none());
        assert!(v.get("split_ms").is_none());
        assert!(v.get("prefill").is_none());
    }

    fn at(t_s: f64, wall_ms: f64, parts: Option<[f64; 4]>) -> StepSample {
        StepSample { t_s, wall_ms, dev_ms: 0.0, gap_ms: None, enqueue_us: 0.0, launch_us: 0.0, wait_ms: 0.0, marked: false, parts, traffic: None }
    }

    #[test]
    fn a_step_is_split_by_what_its_thread_marked() {
        let ms = Duration::from_millis;
        let nap = std::thread::sleep;
        part(Phase::Verify);
        assert_eq!(end_step(), None, "marks before the first token are no step's");
        begin_steps();
        assert_eq!(end_step(), None, "nothing was marked");
        part(Phase::Verify);
        nap(ms(4));
        // a millisecond of that submission was the drafter's
        split(Phase::Verify, Phase::Draft, ms(1));
        assert_eq!(during(Phase::Readout, || { nap(ms(2)); 7 }), 7);
        part(Phase::Other);
        let [verify, drafts, readout, other] = end_step().unwrap();
        assert!(verify >= 3.0 && drafts == 1.0 && readout >= 2.0 && other >= 0.0, "{verify} {drafts} {readout} {other}");
        assert_eq!(end_step(), None, "the next step begins with nothing");
        // never more than there was
        part(Phase::Draft);
        part(Phase::Other);
        split(Phase::Draft, Phase::Other, ms(60_000));
        assert_eq!(end_step().unwrap()[Phase::Draft as usize], 0.0);
    }

    #[test]
    fn a_card_that_counts_replaces_the_model_and_its_split() {
        let mut tl = StepTimeline::default();
        tl.counting(None);
        let f = |v: &json::JsonValue, k: &str| v.get(k).and_then(|x| x.as_f64());
        let count = |secs, read, written, steps, tiles| Counted { secs, read, written, steps, tiles };
        // the prompt: two windows, of which the entry shows the newest beside all of them
        tl.counted(false, count(1.0, 90e9, 10e9, 0, 8));
        tl.counted(false, count(0.5, 40e9, 10e9, 0, 4));
        tl.prefill_done(1500.0);
        let v = json::parse_json(tl.block(1.5, "decode")).unwrap();
        let p = v.get("prefill").unwrap();
        assert_eq!((f(p, "gb"), f(p, "gbps"), f(p, "launches")), (Some(150.0), Some(100.0), Some(12.0)));
        assert_eq!(f(p.get("hbm").unwrap(), "gbps"), Some(100.0));
        assert!(["hbm", "step_ms", "hbm_why"].iter().all(|k| v.get(k).is_none()), "no step ended yet");
        // the reply: steps of 10 ms, half of them the model's
        for i in 1..=100u32 {
            tl.add(at(1.5 + f64::from(i) * 0.01, 10.0, Some([5.0, 2.0, 1.0, 2.0])));
        }
        let v = json::parse_json(tl.block(2.5, "decode")).unwrap();
        assert_eq!((f(&v, "step_ms"), v.get("hbm_why").and_then(|x| x.as_str())), (Some(10.0), Some(NOT_YET)));
        tl.counted(true, count(0.1, 9e9, 1e9, 10, 0));
        tl.counted(true, count(0.9, 162e9, 18e9, 90, 0));
        let v = json::parse_json(tl.block(2.5, "decode")).unwrap();
        let hbm = v.get("hbm").unwrap();
        assert_eq!((f(hbm, "gbps"), f(hbm, "read_gbps"), f(hbm, "gb_per_step")), (Some(200.0), Some(180.0), Some(2.0)));
        assert_eq!(v.get("hbm_basis").and_then(|x| x.as_str()), Some(COUNTED));
        assert!(v.get("hbm_why").is_none());
        assert_eq!((f(&v, "dev_ms"), f(&v, "busy_pct")), (Some(7.0), Some(70.0)));
        let split = v.get("split_ms").unwrap();
        assert_eq!(PHASE_NAMES.map(|p| f(split, p).unwrap()), [5.0, 2.0, 1.0, 2.0]);
        assert!(v.get("split_basis").and_then(|x| x.as_str()).unwrap().starts_with("host clock"));
        // an ended request shows all of its reply
        tl.add(at(2.52, 20.0, Some([15.0, 2.0, 1.0, 2.0])));
        tl.finish();
        let v = json::parse_json(tl.block(2.52, "decode")).unwrap();
        assert_eq!(f(v.get("hbm").unwrap(), "gbps"), Some(190.0));
        assert_eq!(v.get("window_steps").and_then(|x| x.as_u64()), Some(101));
        // a lane read prompt rows meanwhile: the window does not say what a step moves
        tl.reset();
        assert!(tl.counts());
        tl.add(at(1.0, 10.0, None));
        tl.counted(true, count(1.0, 1e9, 1e9, 50, 1));
        let v = json::parse_json(tl.block(1.0, "decode")).unwrap();
        assert_eq!(v.get("hbm").unwrap().get("gb_per_step"), Some(&json::JsonValue::Null));
        assert!(v.get("split_ms").is_none() && v.get("busy_pct").is_none(), "that engine marks nothing");
    }

    #[test]
    fn a_card_that_does_not_count_says_why() {
        let mut tl = StepTimeline::default();
        tl.counting(Some("the \"driver\" does not"));
        tl.reset();
        tl.add(at(1.0, 10.0, None));
        tl.prefill_done(5.0);
        let v = json::parse_json(tl.block(1.0, "decode")).unwrap();
        assert_eq!(v.get("hbm_why").and_then(|x| x.as_str()), Some("the \"driver\" does not"));
        assert!(v.get("hbm").is_none() && v.get("prefill").is_none());
        assert_eq!(v.get("step_ms").and_then(|x| x.as_f64()), Some(10.0));
    }
}
