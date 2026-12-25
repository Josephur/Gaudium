//! Speculative decoding core for the dense Qwen3 / Qwen3.5 / Qwen3.8 engine: multi-row verify step
//! recipes with per-row Gated DeltaNet checkpoints, on-device acceptance, and the decode loop.
//!
//! This is a child module of `engine::qwen3` (declared there with `#[path]`), so it reuses that
//! module's private graph helpers and engine fields without widening their visibility.
//!
//! One launch of a step recipe `g_spec_*_T{T}_C{nch}` does, for `T = K + 1` rows:
//! - **verify**: row 0 = the last accepted token, rows `1..=K` = drafts; embed -> every trunk
//!   layer over `T` rows (causal attention writing KV rows `cursor .. cursor + T`; Gated DeltaNet
//!   layers starting from checkpoint slot `a_in[0]` of the previous step's state ring and writing
//!   one state checkpoint per row into the other ring) -> final norm -> `lm_head` -> argmax;
//! - **accept** (`gaudium_accept_t`): the longest draft prefix with `ids[i + 1] == tokens[i]` ->
//!   `a_out` (row to resume from), `cursor_out = cursor + a + 1`, `emitted` (accepted drafts, then
//!   the bonus token `tokens[a]`, then `-1`);
//! - **draft** (optional, a device drafter such as DSpine): the drafter's context update for the
//!   verified rows and its next block -> `next_ids` (row 0 = the bonus token).
//!
//! All step state stays on the card and alternates between two buffers by step parity (`ids` /
//! `next_ids`, `cursor` / `cursor_out`, `a_in` / `a_out`, `emitted`, the two DeltaNet state
//! rings), so the host only launches, waits, and reads the `emitted` row. With a device drafter
//! nothing the host launches depends on a device value, so the next step is enqueued while the
//! current one runs.
//!
//! Exactness: tokens are always the verify argmax chain, so the stream equals the engine's own
//! non-speculative `K = 0` stream whatever the drafts are; a wrong draft only shortens the
//! accepted prefix. Rows after the accepted prefix leave KV rows and state checkpoints behind
//! that the next step overwrites (KV) or never selects (checkpoints).
//!
//! Sampled requests run the same loop on a second recipe family (`g_spec_*s_T{T}_C{nch}`): the
//! on-card sampler (`engine::sampler`) replaces the argmax, so verify row `i` at cursor `c`
//! draws the token at sequence index `c + i + 1` with that index's noise. The token at an index
//! is a function of (prefix, seed, index) only, so the accept kernel is unchanged ("draft equals
//! the row's token") and the stream equals the `K = 0` stream of the same seed by construction.
//! Greedy requests never launch that family; their graphs and fingerprints are untouched.

use super::*;
use std::collections::{BTreeMap, BTreeSet};
use crate::engine::direct_lanes::LanePace;
use crate::tree::{choose_shape, make_shape, TreeCost, TreeShape, TreeStats};

#[path = "spec_dfusion.rs"]
mod dfusion_wave;
#[path = "draft_context.rs"]
mod draft_context;
#[path = "dflash2.rs"]
pub mod dflash2;
#[path = "dspine.rs"]
pub mod dspine;
// --- mtptree: the MTP drafter and tree verify ---
#[path = "mtp.rs"]
pub mod mtp;
#[path = "tree_step.rs"]
pub mod tree_step;
// --- step: checkpoint-free DeltaNet verify rows (`--gdn-verify replay`) ---
#[path = "spec_replay.rs"]
pub mod replay;
// --- step: DeltaNet verify rows on the MME (`--gdn-verify mme`, not token-identical) ---
#[path = "spec_vmme.rs"]
pub mod vmme;
// --- readout: runtime description and the step launches' byte model (host-only) ---
// --- lanes: batched speculative steps of several requests (`--parallel`) ---
#[path = "spec_lanes.rs"]
pub mod lanes;
#[path = "spec_readout.rs"]
pub mod readout;
// --- lookup: prompt-lookup rows of the chain drafters, and the host's own search ---
#[path = "spec_lookup.rs"]
pub mod lookup;
// --- layerskip: training-free layer-skip self-drafting (issue #293) ---
#[path = "layer_skip.rs"]
pub mod layer_skip;

/// Most verify rows a step may carry (the decode builds of the DeltaNet kernels handle `T <= 32`).
pub const SPEC_MAX_ROWS: u64 = 32;

/// Row recurrence with vector-loaded gate scalars (checkpoint form; served by the step glue).
pub const GDNV_ELF: &str = "GAUDIUM_GDNV_ELF";

/// Kernel ELFs every speculative step needs beyond the trunk's own.
const SPEC_VERIFY_ELFS: &[&str] = &["GAUDIUM_ACCEPTT_ELF"];

/// One request of the host-side oracle drafter (test mode): the known continuation and the
/// generated-token indices whose draft is deliberately replaced by a wrong token.
#[derive(Debug, Clone, Default)]
pub struct OracleRequest {
    pub stream: Vec<i32>,
    pub corrupt: Vec<usize>,
}

#[derive(Debug, Clone)]
pub enum SpecMethod {
    /// A request-pinned DFusion head supplies the chain on the host.
    DFusion,
    /// Drafts come from a known token stream on the host (verify / accept / rollback test).
    Oracle { requests: Vec<OracleRequest> },
    /// The DSpine block drafter runs on the card inside the step recipe.
    DSpine { draft_model: PathBuf },
    /// The DFlash2 block drafter runs on the card inside the step recipe.
    DFlash2 { draft_model: PathBuf },
    /// The target's own MTP head drafts on the card: a chain of `draft_k` tokens, or (`tree`)
    /// a caterpillar tree whose leaves are the head's runner-up candidates. `reference` (tree
    /// only): known streams, one per request, whose first divergence is reported.
    /// `draft_vocab` > 0: the head's readouts cover only the first `draft_vocab` token ids.
    Mtp {
        tree: Option<TreeShape>,
        reference: Vec<Vec<i32>>,
        draft_vocab: u64,
    },
    /// Host oracle drafts laid out on a draft tree (tree verify / accept / path-move test).
    OracleTree {
        requests: Vec<OracleRequest>,
        shape: TreeShape,
    },
    /// A Gemma 4 size's own drafter checkpoint (`-assistant`): a small decoder that attends the
    /// target's K / V state, run on the card inside the step recipe (`engine/gemma4_spec.rs`).
    Assistant { draft_model: PathBuf },
    /// Training-free layer-skip self-drafting (`engine/layer_skip.rs`, issue #293): skips a
    /// selected subset of target layers/sub-blocks during drafting using zero extra weight HBM.
    LayerSkip { schedule: String },
}

impl SpecMethod {
    /// The drafter the lane rule judges (`ln_lane_kind`).
    pub fn lane_kind(&self) -> crate::verified::DraftKind {
        use crate::verified::DraftKind;
        match self {
            SpecMethod::DSpine { .. } => DraftKind::DkDSpine,
            SpecMethod::DFlash2 { .. } => DraftKind::DkDFlash2,
            SpecMethod::Mtp { tree: None, .. } | SpecMethod::Assistant { .. } => DraftKind::DkMtp,
            _ => DraftKind::DkOther,
        }
    }
}

#[derive(Debug, Clone)]
pub struct SpecConfig {
    pub method: SpecMethod,
    /// Drafts verified per launch. One value = fixed width; several = the adaptive policy's set.
    pub draft_k: Vec<u64>,
}

impl SpecConfig {
    /// The drafter checkpoint of a method that has one.
    pub fn draft_model(&self) -> Option<&std::path::Path> {
        match &self.method {
            SpecMethod::DSpine { draft_model } | SpecMethod::DFlash2 { draft_model } | SpecMethod::Assistant { draft_model } => Some(draft_model),
            _ => None,
        }
    }

    pub fn method_name(&self) -> &'static str {
        match self.method {
            SpecMethod::DFusion => "dfusion",
            SpecMethod::Oracle { .. } => "oracle",
            SpecMethod::DSpine { .. } => "dspine",
            SpecMethod::DFlash2 { .. } => "dflash2",
            SpecMethod::Mtp { tree: None, .. } => "mtp",
            SpecMethod::Mtp { .. } => "mtp-tree",
            SpecMethod::OracleTree { .. } => "oracle-tree",
            SpecMethod::Assistant { .. } => "assistant",
            SpecMethod::LayerSkip { .. } => "layerskip",
        }
    }
}

/// Host twin of the chain branch of `gaudium_accept_t`: accepted draft count for one step.
pub fn chain_accept(ids: &[i32], tokens: &[i32]) -> usize {
    // the tokens run out at row `i`: every row before it matched its draft
    match chain_emit(ids, |i| tokens.get(i).copied().ok_or(i)) {
        Ok(toks) => toks.len().saturating_sub(1),
        Err(i) => i,
    }
}

/// The tokens a chain verify step of rows `ids` (`ids[0]` the last token, `ids[1..]` the drafts)
/// emits: row `i`'s token, `pick(i)`, for each row up to and including the first whose token is
/// not the next draft, or the last row. `pick` is called in row order and only for the rows
/// emitted, so a host sampler reads no row past the first miss. The one host form of the accept
/// rule (`chain_accept` is its count of accepted drafts).
// TODO(rusty-bends-overhaul): len(emit) == 1 + the longest i with ids[1..=i] == picks[0..i], at most ids.len().
pub fn chain_emit<E>(ids: &[i32], mut pick: impl FnMut(usize) -> Result<i32, E>) -> Result<Vec<i32>, E> {
    let mut toks = Vec::with_capacity(ids.len());
    for i in 0..ids.len() {
        let tok = pick(i)?;
        toks.push(tok);
        if i + 1 >= ids.len() || ids[i + 1] != tok {
            break;
        }
    }
    Ok(toks)
}

/// [host picks] The tokens a chain verify step emits for a host-picked request (penalties,
/// `logit_bias`, a grammar): [`chain_emit`] over the step's rows `ids` (at most the rows the step
/// computed and the tokens the budget leaves), each row's token from `pick(i)`, the shared
/// per-position pick (`Readout::pick` on row `i`'s logits). An end token ends the step: no row
/// after it is picked, so the grammar and the penalty ledger never see a token past it.
pub(crate) fn host_chain_emit(
    ids: &[i32],
    is_end: impl Fn(i32) -> bool,
    mut pick: impl FnMut(usize) -> Result<i32, String>,
) -> Result<Vec<i32>, String> {
    let mut ended = false;
    let mut toks = chain_emit(ids, |i| {
        if ended {
            // (only reached when the next draft is the end token too: no row is read)
            return Ok::<i32, String>(-1);
        }
        let tok = pick(i)?;
        ended = is_end(tok);
        Ok(tok)
    })?;
    if let Some(e) = toks.iter().position(|&t| t < 0) {
        toks.truncate(e);
    }
    Ok(toks)
}

/// [host picks] What the host's tokens `host` of a step at `cursor` change in the inputs the
/// card left for the next step, whose accept emitted `card`: `None` when they agree; otherwise
/// the row the next step resumes from (`a_in`, the host's accepted drafts), its cursor and its
/// row 0 (the host's last token).
// TODO(rusty-bends-overhaul): a fix resumes from a row the step computed (a < rows) and moves the cursor by exactly the tokens emitted.
pub(crate) fn host_fix(card: &[i32], host: &[i32], cursor: u64, rows: u64) -> Result<Option<(u64, u64, i32)>, String> {
    let Some(&last) = host.last() else {
        return Err("host pick: a verify step emitted no token".into());
    };
    let a = host.len() as u64 - 1;
    if a >= rows {
        return Err(format!("host pick: {} tokens from a step of {rows} rows", host.len()));
    }
    if card == host {
        return Ok(None);
    }
    let next = cursor
        .checked_add(host.len() as u64)
        .ok_or("host pick: the next cursor overflows")?;
    Ok(Some((a, next, last)))
}

/// Verify-width policy of a chain drafter: the candidate widths as chain shapes of the shared
/// tree policy (`crate::tree`: per-position conditional acceptance with a pooled tail for depths
/// not tested yet, expected tokens per millisecond).
///
/// The cost side is a card measurement: every width is launched [`WidthPolicy::MIN_TIMED`] times
/// first (widest first), after which its own measured launch time is used. The measured times
/// outlive a request ([`WidthPolicy::with_cost`] / [`WidthPolicy::into_cost`]): a loaded engine
/// times its widths once, in its first request, and later requests choose from their first
/// launch on (a width costs the same whatever the prompt; what a request has to learn is its
/// own acceptance).
#[derive(Debug, Clone)]
pub struct WidthPolicy {
    shapes: Vec<TreeShape>,
    keys: Vec<String>,
    stats: TreeStats,
    cost: TreeCost,
    /// Steps since draft position `j` was last tested (a step tests positions up to its first
    /// miss, at most its width). An estimate older than [`WidthPolicy::MAX_AGE`] steps is not
    /// trusted: the position falls back to the pooled rate, so a deep position that failed a few
    /// times long ago cannot keep the wide step from being tried again.
    age: Vec<usize>,
}

impl WidthPolicy {
    /// Launches of a width before its measured time replaces "try it".
    pub const MIN_TIMED: usize = 3;
    /// Steps after which an untested position's own acceptance estimate expires.
    pub const MAX_AGE: usize = 48;

    pub fn new(ks: &[u64]) -> Self {
        let mut ks = ks.to_vec();
        ks.sort_unstable_by(|a, b| b.cmp(a));
        let kmax = ks.first().copied().unwrap_or(1) as usize;
        Self {
            keys: ks.iter().map(|k| format!("chain{k}")).collect(),
            shapes: ks
                .iter()
                .map(|&k| make_shape(k as usize, &[], &format!("chain{k}")))
                .collect(),
            stats: TreeStats::new(kmax, 1),
            cost: TreeCost::default(),
            age: vec![0; kmax + 2],
        }
    }

    /// The policy over `ks` with launch times measured earlier (by a previous request).
    pub fn with_cost(ks: &[u64], cost: TreeCost) -> Self {
        let mut p = Self::new(ks);
        p.cost = cost;
        p
    }

    /// The widths it chooses between, widest first.
    pub fn widths(&self) -> impl Iterator<Item = u64> + '_ {
        self.shapes.iter().map(|s| s.spine() as u64)
    }

    /// The launch times measured so far, for the next request's policy.
    pub fn into_cost(self) -> TreeCost {
        self.cost
    }

    fn timed(&self, i: usize) -> usize {
        self.cost.measured.get(&self.keys[i]).map_or(0, |m| m.1)
    }

    /// The `K` to verify next among the widths whose `K + 1` rows fit in `room`; 0 if none fits.
    pub fn choose(&self, room: u64) -> u64 {
        self.choose_with_pending(room, &[])
    }

    /// [`Self::choose`] with the widths of the launches still in flight (`pending`), which count
    /// as timed already: with enqueue-ahead a width would otherwise be launched once more per
    /// launch in flight than its timing needs.
    pub fn choose_with_pending(&self, room: u64, pending: &[u64]) -> u64 {
        self.choose_from(&self.stats, &self.age, room, pending, &|_| true, false)
    }

    /// The launch times with a straight line through the two widest timed widths standing in
    /// for the widths not timed yet (a step's time grows with its rows): what `lazy` choices
    /// compare instead of launching a wide step only to time it.
    fn cost_extrapolated(&self) -> TreeCost {
        let mut cost = self.cost.clone();
        let mut timed: Vec<(f64, f64)> = (0..self.shapes.len())
            .filter(|&i| self.timed(i) >= Self::MIN_TIMED)
            .map(|i| (self.shapes[i].n_nodes() as f64, self.cost.measured[&self.keys[i]].0))
            .collect();
        timed.sort_by(|a, b| a.0.total_cmp(&b.0));
        if let [.., a, b] = timed[..] {
            let per_row = ((b.1 - a.1) / (b.0 - a.0)).max(0.0);
            for i in 0..self.shapes.len() {
                if self.timed(i) < Self::MIN_TIMED {
                    let ms = b.1 + (self.shapes[i].n_nodes() as f64 - b.0) * per_row;
                    cost.measured
                        .insert(self.keys[i].clone(), (ms.max(a.1.min(b.1)), Self::MIN_TIMED));
                }
            }
        }
        cost
    }

    /// [`Self::choose_with_pending`] on another acceptance record (`stats`, `age`: a signal
    /// class's, [`SignalPolicy`]) and with the widths limited to those `ok` allows; the launch
    /// times are this policy's. `lazy`: only the two narrowest widths are launched to be timed;
    /// a wider one is compared at the time the line through the timed ones gives it
    /// ([`Self::cost_extrapolated`]) until its own launches have timed it. Where a row is
    /// expensive (a long context) a wide step launched only for its timing costs more than it
    /// tells.
    fn choose_from(
        &self,
        stats: &TreeStats,
        age: &[usize],
        room: u64,
        pending: &[u64],
        ok: &dyn Fn(u64) -> bool,
        lazy: bool,
    ) -> u64 {
        let fits: Vec<usize> = (0..self.shapes.len())
            .filter(|&i| {
                self.shapes[i].n_nodes() as u64 <= room && ok(self.shapes[i].spine() as u64)
            })
            .collect();
        let in_flight = |i: usize| {
            let k = self.shapes[i].spine() as u64;
            pending.iter().filter(|&&p| p == k).count()
        };
        // (the shapes are listed widest first)
        let to_time = if lazy {
            &fits[fits.len().saturating_sub(2)..]
        } else {
            &fits[..]
        };
        if let Some(&i) = to_time
            .iter()
            .find(|&&i| self.timed(i) + in_flight(i) < Self::MIN_TIMED)
        {
            return self.shapes[i].spine() as u64;
        }
        // a width not launched for long is timed once more: the context it was timed at is gone
        if let Some(&i) = to_time
            .iter()
            .find(|&&i| self.cost.stale(&self.keys[i]) && in_flight(i) == 0)
        {
            return self.shapes[i].spine() as u64;
        }
        let cands: Vec<TreeShape> = fits.iter().map(|&i| self.shapes[i].clone()).collect();
        let keys: Vec<&str> = fits.iter().map(|&i| self.keys[i].as_str()).collect();
        // expired per-position estimates count as untested (the pooled rate stands in)
        let mut stats = stats.clone();
        for (j, &age) in age.iter().enumerate().skip(2) {
            if age > Self::MAX_AGE && j < stats.cn.len() {
                stats.cn[j] = 0;
            }
        }
        let extrapolated;
        let cost = if lazy {
            extrapolated = self.cost_extrapolated();
            &extrapolated
        } else {
            &self.cost
        };
        choose_shape(&stats, &cands, cost, None, &keys).map_or(0, |c| cands[c].spine() as u64)
    }

    /// [lanes] Expected tokens of a step that verifies `k` drafts (its accepted drafts and the
    /// bonus token), by the acceptance seen so far; estimates of positions untested for longer
    /// than [`WidthPolicy::MAX_AGE`] steps count as untested, as in [`Self::choose`]. 0 for a
    /// width this policy does not have.
    pub fn expected_tokens(&self, k: u64) -> f64 {
        let Some(i) = self.shapes.iter().position(|s| s.spine() as u64 == k) else {
            return 0.0;
        };
        let mut stats = self.stats.clone();
        for (j, &age) in self.age.iter().enumerate().skip(2) {
            if age > Self::MAX_AGE && j < stats.cn.len() {
                stats.cn[j] = 0;
            }
        }
        stats.expected_tokens(&self.shapes[i])
    }

    /// Records acceptance for `k` drafts without touching the latency model (used when a
    /// multi-lane launch time cannot be attributed to a single lane's width).
    pub fn observe_acceptance(&mut self, k: u64, accepted: usize) {
        if let Some(i) = self.shapes.iter().position(|s| s.spine() as u64 == k) {
            self.stats.observe(&self.shapes[i], accepted, accepted);
            let tested = (k as usize).min(accepted + 1);
            for (j, age) in self.age.iter_mut().enumerate().skip(1) {
                *age = if j <= tested { 0 } else { *age + 1 };
            }
        }
    }

    /// A step verified `k` drafts, the first `accepted` of them were right, and it took `ms`.
    pub fn observe(&mut self, k: u64, accepted: usize, ms: f64) {
        if let Some(i) = self.shapes.iter().position(|s| s.spine() as u64 == k) {
            self.stats.observe(&self.shapes[i], accepted, accepted);
            self.cost.observe(&self.keys[i], ms);
            let tested = (k as usize).min(accepted + 1);
            for (j, age) in self.age.iter_mut().enumerate().skip(1) {
                *age = if j <= tested { 0 } else { *age + 1 };
            }
        }
    }

    /// The acceptance side of [`Self::observe`] on another record (a signal class's).
    fn observe_into(&self, stats: &mut TreeStats, age: &mut [usize], k: u64, accepted: usize) {
        if let Some(i) = self.shapes.iter().position(|s| s.spine() as u64 == k) {
            stats.observe(&self.shapes[i], accepted, accepted);
            let tested = (k as usize).min(accepted + 1);
            for (j, age) in age.iter_mut().enumerate().skip(1) {
                *age = if j <= tested { 0 } else { *age + 1 };
            }
        }
    }
}

/// What one lane may have verified in a step that several take together.
#[derive(Debug, Clone, PartialEq)]
pub struct LaneShare {
    /// The rows it has to have.
    pub least: usize,
    /// The tokens it expects of one row, of two, and so on up to the most it may have.
    pub tokens: Vec<f64>,
}

impl LaneShare {
    fn most(&self, rows: usize) -> usize {
        self.tokens.len().min(rows)
    }
}

/// The rows of a step that several lanes take together. The step has as many of each, but a row that
/// a lane leaves unused costs next to nothing, and one it does use reads experts of its own. So this
/// picks the step and the rows of every lane in it that give all lanes together the most tokens per
/// millisecond. What each lane may expect of its drafts the caller knows; the times are measured: one
/// of each step, and one a row in use that all steps have in common.
#[derive(Debug, Clone, Default)]
pub struct SharedWidth {
    cost: TreeCost,
    /// Rows a lane and rows in use of the steps timed.
    taken: BTreeSet<(usize, usize)>,
    /// Steps by rows a lane whose first launches, which also load them, are still due.
    loaded: BTreeMap<usize, usize>,
    row_ms: Option<f64>,
    /// Milliseconds of all steps so far.
    clock: f64,
    /// Whether drafts pay, for a lane that writes alone and for several.
    pays: [Pays; 2],
}

/// Whether the drafts of some lanes give more tokens a millisecond than steps of one row of each. The
/// clock and the tokens the lanes kept decide; the tokens are the same either way.
#[derive(Debug, Clone, Default)]
struct Pays {
    /// Rounds with drafts since they were taken up, [`SharedWidth::WINDOW`] at most, and what one of them
    /// was worth in steps of one row: the mean, and how far one is from it (squared).
    rounds: u32,
    gain: f64,
    spread: f64,
    /// Milliseconds of such a round.
    ms: f64,
    /// The next wait for a trial, in longest ones (0: the first, [`SharedWidth::FIRST`]).
    wait: f64,
    paused: Option<Pause>,
}

/// Lanes that may draft and do not.
#[derive(Debug, Clone)]
struct Pause {
    /// When the drafts stopped, and how long until they are tried again: for the same requests, and when
    /// all of those are gone.
    since: f64,
    wait: f64,
    others: f64,
    /// The lanes that wrote then and have the same request still.
    of: BTreeSet<usize>,
}

impl Pays {
    /// The most a round may be worth by what was seen.
    fn most(&self) -> f64 {
        self.gain + 2. * (self.spread / f64::from(self.rounds.max(1))).sqrt()
    }
}

impl SharedWidth {
    /// The step of one row that a lane which writes alone has to itself: its rows in [`Self::observe`].
    pub const OWN_ROW: usize = 0;
    /// Rounds with drafts that say what one is worth now.
    const WINDOW: u32 = 32;
    /// How much more a round has to be worth than a step of one row for that one's time to be believed
    /// when it is out of date.
    const CLEAR: f64 = 1.25;
    /// The first wait, in longest ones. Each trial in a row that finds the same makes the next twice as long.
    /// The first tokens of a reply say little about the others, and one request little about the next.
    const FIRST: f64 = 0.25;
    /// Rows in use must differ this much (as a sum of squares) before they say what one costs.
    const SPREAD: f64 = 18.0;
    /// The first launches of a step, one on either side of the caches, are not timed.
    const LOADS: usize = 2;

    fn key(rows: usize, used: usize) -> String {
        format!("shared{rows}/{used}")
    }

    /// The timed steps of `rows` rows a lane that are not out of date: rows in use, ms, weight.
    fn times(&self, rows: usize) -> impl Iterator<Item = (f64, f64, f64)> + '_ {
        self.taken.range((rows, 0)..(rows + 1, 0)).filter_map(|&(rows, used)| {
            let key = Self::key(rows, used);
            let &(ms, n) = self.cost.measured.get(&key).filter(|_| !self.cost.stale(&key))?;
            Some((used as f64, ms, n.min(8) as f64))
        })
    }

    /// Of those steps: launches, and the mean rows in use and ms.
    fn mean(&self, rows: usize) -> (f64, f64, f64) {
        let (n, used, ms) = self.times(rows).fold((0., 0., 0.), |(n, u, m), (used, ms, w)| (n + w, u + w * used, m + w * ms));
        (n, used / n.max(1.), ms / n.max(1.))
    }

    /// What a step of `plain` rows ([`Self::OWN_ROW`] or 1) takes `lanes` lanes, and whether that is out
    /// of date. `None`: it was not timed yet.
    fn plain_ms(&self, plain: usize, lanes: usize) -> Option<(f64, bool)> {
        let (n, used, ms) = self.mean(plain);
        let fresh = n >= WidthPolicy::MIN_TIMED as f64;
        let (n, used, ms) = if fresh {
            (n, used, ms)
        } else {
            let all = self.taken.range((plain, 0)..(plain + 1, 0)).filter_map(|&(rows, used)| Some((used as f64, self.cost.measured.get(&Self::key(rows, used))?)));
            let (n, used, ms) = all.fold((0., 0., 0.), |(n, u, m), (used, &(ms, k))| (n + k as f64, u + k as f64 * used, m + k as f64 * ms));
            (n, used / n.max(1.), ms / n.max(1.))
        };
        (n >= WidthPolicy::MIN_TIMED as f64).then(|| ((ms + self.row_ms.unwrap_or(0.) * (lanes as f64 - used)).max(1e-3), !fresh))
    }

    /// Lane `lane` starts to write for another request.
    pub fn begins(&mut self, lane: usize) {
        self.pays.iter_mut().filter_map(|p| p.paused.as_mut()).for_each(|p| {
            p.of.remove(&lane);
        });
    }

    /// Whether `lanes` that may draft do so in their next step; else each has one row, in a step of
    /// `plain` rows. Drafts stop where they are clearly worth less than those steps by the time and the
    /// tokens of the last rounds, and are tried again: soon at first and for other requests, in the end as
    /// often as [`LanePace`] tries a slower way.
    // TODO(rusty-bends-overhaul): drafts that stopped are tried again after a bounded time, and once they
    // are taken up they stay for `LanePace::TRIAL` rounds at least.
    pub fn drafts(&mut self, plain: usize, lanes: &[usize]) -> bool {
        let Some((_, old)) = self.plain_ms(plain, lanes.len()) else { return false };
        let way = &mut self.pays[usize::from(lanes.len() > 1)];
        if let Some(pause) = &way.paused {
            let same = lanes.iter().any(|lane| pause.of.contains(lane));
            if self.clock - pause.since < if same { pause.wait } else { pause.others } {
                return false;
            }
            *way = Pays { wait: if same { way.wait } else { 0. }, ..Pays::default() };
            return true;
        }
        if way.rounds < LanePace::TRIAL {
            return true;
        }
        if old && way.gain < Self::CLEAR {
            return false;
        }
        if way.most() >= 1. {
            return true;
        }
        // (a trial loses what its rounds are worth less, and a round without drafts, behind which the
        // drafters start again)
        let lost = way.ms * (1. + (1. - way.gain) * f64::from(LanePace::TRIAL));
        // (drafts that paid for long are no trial that failed)
        let wait = if way.rounds < Self::WINDOW { way.wait.max(Self::FIRST) } else { Self::FIRST };
        way.wait = (2. * wait).min(1.);
        let longest = lost * LanePace::PAYS;
        way.paused = Some(Pause { since: self.clock, wait: wait * longest, others: Self::FIRST * longest, of: lanes.iter().copied().collect() });
        false
    }

    /// `lanes` lanes took a round of `rows` rows with drafts, which gave `tokens` tokens a lane in `ms`
    /// milliseconds. `plain`: as for [`Self::drafts`]. (Before [`Self::observe`] of the same round.)
    pub fn drafted(&mut self, (plain, lanes): (usize, usize), rows: usize, tokens: f64, ms: f64) {
        let Some((one, _)) = self.plain_ms(plain, lanes) else { return };
        if self.loaded.get(&rows).is_none_or(|&n| n < Self::LOADS) || ms <= 0. {
            return;
        }
        let way = &mut self.pays[usize::from(lanes > 1)];
        way.rounds = (way.rounds + 1).min(Self::WINDOW);
        let part = 1. / f64::from(way.rounds);
        let off = tokens * one / ms - way.gain;
        way.gain += part * off;
        way.spread = (1. - part) * (way.spread + part * off * off);
        way.ms += part * (ms - way.ms);
    }

    /// The step to take of `options`, by its rows a lane, and the rows in use of each of `lanes`. A
    /// step not timed yet, or not for long, is taken to be timed.
    // TODO(rusty-bends-overhaul): the result is one of the options (`None` only if there is none), and
    // each lane has between the rows it needs and the most it may have, no more than the step has.
    pub fn choose(&self, options: &[usize], lanes: &[LaneShare]) -> Option<(usize, Vec<usize>)> {
        let least = |rows: usize| -> Vec<usize> { lanes.iter().map(|l| l.least.min(l.most(rows)).max(1)).collect() };
        let most = |rows: usize| -> Vec<usize> { lanes.iter().map(|l| l.most(rows).max(1)).collect() };
        if let Some(&rows) = options.iter().find(|&&rows| self.mean(rows).0 < WidthPolicy::MIN_TIMED as f64) {
            return Some((rows, most(rows)));
        }
        let row_ms = match self.row_ms {
            Some(ms) => ms,
            // what a row costs shows in a step that has fewer, if these lanes can have that many fewer
            None => {
                let rows = *options.iter().max()?;
                let few = least(rows);
                let timed = self.cost.measured.get(&Self::key(rows, few.iter().sum())).map_or(0, |m| m.1);
                if timed < WidthPolicy::MIN_TIMED {
                    return Some((rows, few));
                }
                0.
            }
        };
        let expected = |used: &[usize]| -> f64 { lanes.iter().zip(used).map(|(l, &n)| l.tokens.get(n - 1).copied().unwrap_or(1.)).sum() };
        let of = |&rows: &usize| {
            let (_, mean_used, mean_ms) = self.mean(rows);
            let mut used = least(rows);
            let mut ms = (mean_ms + row_ms * (used.iter().sum::<usize>() as f64 - mean_used)).max(1e-3);
            let mut tokens = expected(&used);
            // the row that promises most goes first, as long as it gives more than the step does
            loop {
                let gain = |i: usize| (used[i] < lanes[i].most(rows)).then(|| lanes[i].tokens[used[i]] - lanes[i].tokens[used[i] - 1]);
                let next = (0..lanes.len()).filter_map(|i| Some((i, gain(i)?))).max_by(|a, b| a.1.total_cmp(&b.1).then(b.0.cmp(&a.0)));
                let Some((i, gain)) = next.filter(|&(_, gain)| gain > 0. && gain * ms > row_ms * tokens) else { break };
                used[i] += 1;
                tokens += gain;
                ms += row_ms;
            }
            (rows, used, tokens / ms)
        };
        options.iter().map(of).max_by(|a, b| a.2.total_cmp(&b.2)).map(|(rows, used, _)| (rows, used))
    }

    /// A round of steps of `rows` rows a lane, `used` of all of them in use, its drafts among it, took
    /// `ms`.
    pub fn observe(&mut self, rows: usize, used: usize, ms: f64) {
        self.clock += ms;
        let loads = self.loaded.entry(rows).or_default();
        if *loads < Self::LOADS {
            *loads += 1;
            return;
        }
        self.cost.observe(&Self::key(rows, used), ms);
        self.taken.insert((rows, used));
        // the slope all steps have in common, each around its own mean
        let widths: BTreeSet<usize> = self.taken.iter().map(|t| t.0).collect();
        let (mut both, mut spread) = (0., 0.);
        for rows in widths {
            let (_, mean_used, mean_ms) = self.mean(rows);
            for (used, ms, w) in self.times(rows) {
                both += w * (used - mean_used) * (ms - mean_ms);
                spread += w * (used - mean_used) * (used - mean_used);
            }
        }
        if spread >= Self::SPREAD {
            self.row_ms = Some((both / spread).max(0.));
        }
    }
}

/// What a gated step's walk and lookup tail said about the rows they laid out for the next step
/// (entries 1..=3 of its `a_out`, [`dspine::GATE_WORDS`]).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct GateReport {
    /// Rows the next step computes (the root and its acceptable drafts).
    pub valid: u64,
    /// Rows the walk trusts (the root and the drafts above its cut probability).
    pub trusted: u64,
    /// Prompt-lookup rows laid out (0: none).
    pub lookup: u64,
}

/// The match the lookup branch needs, moved during a request by how the rows it lays out fare.
///
/// Lookup rows at a cut chain replace the block's own drafts, so a false match costs tokens
/// (prose repeats short phrases) while a true copy gains many. Nothing in a single match tells
/// the two apart, but the request does: a request starts with the strict threshold, moves to
/// the low one once the branch's rows are accepted, and returns when they fail. The threshold
/// in force is entry 3 of the card's thresholds tensor ([`dspine::GATE_CFG`]); any value only
/// changes which rows are proposed.
#[derive(Debug, Clone)]
pub struct BranchThreshold {
    strict: u64,
    low: u64,
    /// Where the branch's lookup rows start (`--draft-lookup-branch`): how many of the block's
    /// drafts stay in front of them.
    mode: crate::verified::LookupMode,
    /// The threshold in force.
    pub now: u64,
    /// Recent accepted lookup rows of the steps whose lookup rows started at a cut chain.
    ema: Option<f64>,
    /// Launches under the low threshold, and changes of threshold (report only).
    pub at_low: u64,
    pub changes: u64,
}

impl BranchThreshold {
    /// Accepted lookup rows per branch step above which the low threshold is taken, and below
    /// which the strict one returns (between the two the threshold stays).
    const GOOD: f64 = 6.0;
    const BAD: f64 = 3.0;
    const ALPHA: f64 = 0.3;

    pub fn new(strict: u64, low: u64, mode: crate::verified::LookupMode) -> Self {
        Self {
            strict,
            low: low.min(strict),
            mode,
            now: strict,
            ema: None,
            at_low: 0,
            changes: 0,
        }
    }

    /// A step of `launched` drafts whose rows the report `rows` described accepted `accepted`
    /// drafts, for a block of `k` drafts. Returns the new threshold when it changes.
    ///
    /// Only accepted lookup rows count. The drafts in front of them (the ones the walk trusts,
    /// in the cut mode: `ds_lookup_cut`) are the block's own and would have been accepted
    /// without a lookup row, so they say nothing about the match. A step that tested no lookup
    /// row says nothing either: a narrow step that ends before the lookup rows begin, or one
    /// whose chain broke at a draft in front of them.
    pub fn observe(
        &mut self,
        rows: &GateReport,
        k: u64,
        launched: u64,
        accepted: usize,
    ) -> Option<u64> {
        if rows.lookup == 0 || crate::verified::ds_walk_whole(rows.trusted, k) {
            return None; // not a branch step (no lookup rows, or they followed a whole block)
        }
        let kept = crate::verified::ds_lookup_cut(self.mode, k, rows.trusted);
        let accepted = accepted as u64;
        if launched <= kept || accepted < kept {
            return None; // the first lookup row was never reached
        }
        let a = (accepted - kept) as f64;
        let e = self.ema.map_or(a, |e| e + Self::ALPHA * (a - e));
        self.ema = Some(e);
        let want = if e >= Self::GOOD {
            self.low
        } else if e <= Self::BAD {
            self.strict
        } else {
            self.now
        };
        (want != self.now).then(|| {
            self.now = want;
            self.changes += 1;
            want
        })
    }
}

/// Kinds of report [`SignalPolicy`] keeps an acceptance record for.
pub const SIGNAL_CLASSES: usize = 7;

/// The kinds of a step whose walk trusts its whole block, without and with lookup rows after it.
const CLASS_WHOLE_BLOCK: usize = 4;
const CLASS_LOOKUP_TAIL: usize = 6;

/// The kind of a report for a block of `k` drafts: how far the walk trusts its block (classes
/// 0..=3: up to 1, 3, 7 drafts, more; 4: the whole block), or that lookup rows were laid out
/// (5: at a cut chain, 6: after a whole block).
pub fn signal_class(r: &GateReport, k: u64) -> usize {
    let whole = crate::verified::ds_walk_whole(r.trusted, k);
    match (r.lookup > 0, whole, r.trusted.saturating_sub(1)) {
        (true, false, _) => 5,
        (true, true, _) => 6,
        (false, true, _) => 4,
        (false, false, 0..=1) => 0,
        (false, false, 2..=3) => 1,
        (false, false, 4..=7) => 2,
        (false, false, _) => 3,
    }
}

/// The width policy of a gated chain drafter: [`WidthPolicy`] with one acceptance record per
/// kind of report the card gave when a step's width was chosen ([`signal_class`]).
///
/// The walk says how far it trusts its drafts and the lookup tail whether it found a match, one
/// step before the rows they describe are verified. Neither is calibrated, and with two launches
/// in flight the report a width is chosen from is one step old. So nothing is assumed about what
/// a report means: each kind has its own per-position acceptance, learned from the steps whose
/// width was chosen under it, and the choice is the one of [`WidthPolicy`] (expected tokens per
/// measured millisecond) on that record. A kind that says nothing about acceptance converges to
/// the pooled record and the choice to the plain policy's; a kind that does (lookup rows on
/// copied text) gets the wide steps while the others keep the narrow ones. The launch times are
/// shared: a width costs the same whatever was reported.
#[derive(Debug, Clone)]
pub struct SignalPolicy {
    base: WidthPolicy,
    per: Vec<Option<(TreeStats, Vec<usize>)>>,
    /// Per class: launches, drafts verified, drafts accepted (report only).
    pub seen: [(u64, u64, u64); SIGNAL_CLASSES],
    /// Time only the two narrowest widths by launching them (`WidthPolicy::choose_from`).
    pub lazy_wide: bool,
}

impl SignalPolicy {
    /// Prior conditional acceptance of lookup rows (classes 5 and 6), first and later positions:
    /// where a long match exists the copy usually continues, so the first such step is worth
    /// its widest form where rows are cheap (the measured step times decide); a wrong guess is
    /// unlearned within a few steps.
    const LOOKUP_PRIOR: (f64, f64) = (0.9, 0.95);

    pub fn new(base: WidthPolicy) -> Self {
        Self {
            base,
            per: vec![None; SIGNAL_CLASSES],
            seen: [(0, 0, 0); SIGNAL_CLASSES],
            lazy_wide: false,
        }
    }

    pub fn into_cost(self) -> TreeCost {
        self.base.into_cost()
    }

    /// The record a class starts from: the lookup classes from their prior, the others from
    /// what the request has shown so far.
    fn fresh(&self, class: usize) -> (TreeStats, Vec<usize>) {
        if class >= 5 {
            let s = &self.base.stats;
            (
                TreeStats::with_priors(
                    s.dmax,
                    s.kt,
                    Self::LOOKUP_PRIOR.0,
                    Self::LOOKUP_PRIOR.1,
                    0.35,
                    s.alpha,
                ),
                vec![0; self.base.age.len()],
            )
        } else {
            (self.base.stats.clone(), self.base.age.clone())
        }
    }

    /// The `K` to verify next among the widths that fit in `room` and that `ok` allows, given
    /// the kind of the last report (`None`: no report yet).
    pub fn choose(
        &self,
        class: Option<usize>,
        room: u64,
        pending: &[u64],
        ok: &dyn Fn(u64) -> bool,
    ) -> u64 {
        match class {
            None => self.base.choose_from(
                &self.base.stats,
                &self.base.age,
                room,
                pending,
                ok,
                self.lazy_wide,
            ),
            Some(c) => {
                let fresh;
                let (stats, age) = match &self.per[c] {
                    Some(r) => (&r.0, &r.1),
                    None => {
                        fresh = self.fresh(c);
                        (&fresh.0, &fresh.1)
                    }
                };
                self.base
                    .choose_from(stats, age, room, pending, ok, self.lazy_wide)
            }
        }
    }

    /// A step whose width was chosen under `class` verified `k` drafts, accepted the first
    /// `accepted` and took `ms`.
    pub fn observe(&mut self, class: Option<usize>, k: u64, accepted: usize, ms: f64) {
        if let Some(c) = class {
            let mut rec = self.per[c].take().unwrap_or_else(|| self.fresh(c));
            self.base.observe_into(&mut rec.0, &mut rec.1, k, accepted);
            self.per[c] = Some(rec);
            let e = &mut self.seen[c];
            *e = (e.0 + 1, e.1 + k, e.2 + accepted as u64);
        }
        self.base.observe(k, accepted, ms);
    }
}

// ============================================================================
// Graph builders
// ============================================================================

/// Gated DeltaNet layer over `t` verify rows with per-row state checkpoints: the recurrent and
/// conv states are read from slot `slot[0]` of `{.., ns}` rings and one checkpoint per row is
/// written to `S_ckpt` / `cs_ckpt` (flags: per-row checkpoints, final `S_out` / `cs_out` skipped).
#[allow(clippy::too_many_arguments)]
fn append_linear_layer_ckpt(
    gb: &mut GraphBuilder,
    spec: &ModelSpec,
    x: TensorId,
    h_pre: Option<TensorId>,
    slot: TensorId,
    lpfx: &str,
    t: u64,
    ns: u64,
    wnext_norm: Option<(&str, &str)>,
    fast_rows: bool,
) -> (TensorId, Option<TensorId>) {
    let hid = spec.hidden;
    let hv = spec.gdn_v_heads;
    let dl = spec.gdn_v_dim;
    let (qkvz, ba) = append_linear_proj(gb, spec, x, h_pre, lpfx, t);
    let core = append_gdn_ckpt_core(gb, spec, qkvz, ba, slot, lpfx, lpfx, t, ns, fast_rows);
    let attn = add_linear_bf16_interm(
        gb,
        core,
        &format!("{lpfx}W_o"),
        hv * dl,
        hid,
        t,
        &format!("{lpfx}attn"),
    );
    super::append_post_and_mlp(gb, spec, x, attn, lpfx, t, true, wnext_norm)
}

/// The recurrence of a Gated DeltaNet layer over `t` verify rows that keeps one state checkpoint
/// per row: it starts from slot `slot` of the state rings `S_in` / `cs_in` (`ns` slots) and
/// writes the state after every row into `S_ckpt` / `cs_ckpt` -> `core {hv * dl, t}`. `wpfx`
/// names the layer's weights, `spfx` the core's own tensors and nodes (one prefix per lane in a
/// batched step).
#[allow(clippy::too_many_arguments)]
pub(crate) fn append_gdn_ckpt_core(
    gb: &mut GraphBuilder,
    spec: &ModelSpec,
    qkvz: TensorId,
    ba: TensorId,
    slot: TensorId,
    wpfx: &str,
    spfx: &str,
    t: u64,
    ns: u64,
    fast_rows: bool,
) -> TensorId {
    let hv = spec.gdn_v_heads;
    let dl = spec.gdn_v_dim;
    let qkv = spec.gdn_qkv_dim();
    let hvp = spec.gdn_hvp();

    let conv_w =
        gb.get_or_add_persistent_tensor(format!("{wpfx}conv_w"), SynDataType::Float, &[qkv, 4]);
    let conv_b =
        gb.get_or_add_persistent_tensor(format!("{wpfx}conv_b"), SynDataType::Float, &[qkv]);
    let cs_in = gb.add_persistent_tensor(format!("{spfx}cs_in"), SynDataType::Float, &[qkv, 3, ns]);
    let cs_out = gb.add_persistent_tensor(format!("{spfx}cs_out"), SynDataType::Float, &[qkv, 3]);
    let cs_ckpt =
        gb.add_persistent_tensor(format!("{spfx}cs_ckpt"), SynDataType::Float, &[qkv, 3, t]);
    let q = gb.add_intermediate(format!("{spfx}q"), SynDataType::Float, &[dl, hv, t]);
    let k = gb.add_intermediate(format!("{spfx}k"), SynDataType::Float, &[dl, hv, t]);
    let v = gb.add_intermediate(format!("{spfx}v"), SynDataType::Float, &[dl, hv, t]);
    gb.add_node(
        "gaudium_gdn_prep",
        format!("{spfx}gdn_prep"),
        &[qkvz, conv_w, cs_in, conv_b, slot],
        &[q, k, v, cs_out, cs_ckpt],
        &u32_params(&[2 | 16]),
    );

    let a_log = gb.get_or_add_persistent_tensor(format!("{wpfx}A_log"), SynDataType::Float, &[hvp]);
    let dt_bias =
        gb.get_or_add_persistent_tensor(format!("{wpfx}dt_bias"), SynDataType::Float, &[hvp]);
    let eg = gb.add_intermediate(format!("{spfx}eg"), SynDataType::Float, &[hvp, t]);
    let beta = gb.add_intermediate(format!("{spfx}beta"), SynDataType::Float, &[hvp, t]);
    gb.add_node(
        "gaudium_gdn_gate",
        format!("{spfx}gdn_gate"),
        &[ba, a_log, dt_bias],
        &[eg, beta],
        &[],
    );

    let s_in = gb.add_persistent_tensor(
        format!("{spfx}S_in"),
        SynDataType::Float,
        &[64, 256, hv, ns],
    );
    let s_out =
        gb.add_persistent_tensor(format!("{spfx}S_out"), SynDataType::Float, &[64, 256, hv]);
    let s_ckpt = gb.add_persistent_tensor(
        format!("{spfx}S_ckpt"),
        SynDataType::Float,
        &[64, 256, hv, t],
    );
    let o = gb.add_intermediate(format!("{spfx}o"), SynDataType::Float, &[dl, hv, t]);
    // [step] the same rows through the kernel build with vector-loaded gate scalars when the
    // step family carries it (bit-identical outputs)
    let gdn_guid = if fast_rows {
        "gaudium_gdn_f32v"
    } else {
        "gaudium_gdn_f32"
    };
    gb.add_node(
        gdn_guid,
        format!("{spfx}gdn"),
        &[s_in, q, k, v, eg, beta, slot],
        &[o, s_out, s_ckpt],
        &u32_params(&[1 | 16]),
    );

    let norm_w =
        gb.get_or_add_persistent_tensor(format!("{wpfx}norm_w"), SynDataType::Float, &[dl]);
    if super::can_fuse_gdn_post_fp8(gb, spec, spfx, wpfx) {
        let cs = gb.get_or_add_persistent_tensor(
            format!("{wpfx}core_cs"),
            SynDataType::Float,
            &[1],
        );
        let core_xq =
            gb.add_intermediate(format!("{spfx}core_xq"), SynDataType::Fp8_143, &[hv * dl, t]);
        gb.add_node(
            "gaudium_gdn_post_fp8",
            format!("{spfx}gdn_post"),
            &[o, qkvz, norm_w, cs],
            &[core_xq],
            &u32_params(&[0u32]),
        );
        return core_xq;
    }
    let core = gb.add_intermediate(format!("{spfx}core"), SynDataType::Bf16, &[hv * dl, t]);
    gb.add_node(
        "gaudium_gdn_post",
        format!("{spfx}gdn_post"),
        &[o, qkvz, norm_w],
        &[core],
        &u32_params(&[0u32]),
    );
    core
}

/// [lanes] The checkpoint-form DeltaNet core of several slots side by side (`widths[j]` rows of
/// slot `j`, in slot order, in `qkvz` / `ba`): the same kernels as [`append_gdn_ckpt_core`] on
/// each slot's rows, emitted stage by stage across the slots so that no slot's stage waits on
/// its own previous one: every slot's conv prep, then the gate of every row at once, every
/// slot's recurrence, then the output norm and gate of every row at once (the gate and the
/// post kernel compute each row on its own). `slots[j]` = slot `j`'s ring slot to read,
/// `spfx[j]` its tensors' prefix (which also names its lane's state buffers).
#[allow(clippy::too_many_arguments)]
pub(crate) fn append_gdn_ckpt_slots(
    gb: &mut GraphBuilder,
    spec: &ModelSpec,
    qkvz: TensorId,
    ba: TensorId,
    slots: &[TensorId],
    wpfx: &str,
    spfx: &[String],
    widths: &[u64],
    ns: u64,
    fast_rows: bool,
) -> TensorId {
    let hv = spec.gdn_v_heads;
    let dl = spec.gdn_v_dim;
    let qkv = spec.gdn_qkv_dim();
    let hvp = spec.gdn_hvp();
    let rows = dspine::packed_rows(widths);
    let f32t = SynDataType::Float;
    let split = |gb: &mut GraphBuilder, x: TensorId, dims: &[u64], axis: usize, name: &str| -> Vec<TensorId> {
        let parts: Vec<TensorId> = widths
            .iter()
            .enumerate()
            .map(|(j, &w)| {
                let mut d = dims.to_vec();
                d[axis] = w;
                gb.add_intermediate(format!("{}{name}", spfx[j]), f32t, &d)
            })
            .collect();
        gb.op_split(format!("{wpfx}{name}_split"), x, &parts, axis as u32);
        parts
    };
    let qkvzs: Vec<TensorId> = {
        let parts: Vec<TensorId> = widths
            .iter()
            .enumerate()
            .map(|(j, &w)| gb.add_intermediate(format!("{}qkvz", spfx[j]), SynDataType::Bf16, &[spec.gdn_qkvz_dim(), w]))
            .collect();
        gb.op_split(format!("{wpfx}qkvz_split"), qkvz, &parts, 1);
        parts
    };

    // 1. every slot's conv prep (its own conv state ring)
    let conv_w = gb.get_or_add_persistent_tensor(format!("{wpfx}conv_w"), f32t, &[qkv, 4]);
    let conv_b = gb.get_or_add_persistent_tensor(format!("{wpfx}conv_b"), f32t, &[qkv]);
    let mut qkv_s = Vec::with_capacity(widths.len());
    for (j, &t) in widths.iter().enumerate() {
        let sp = &spfx[j];
        let cs_in = gb.add_persistent_tensor(format!("{sp}cs_in"), f32t, &[qkv, 3, ns]);
        let cs_out = gb.add_persistent_tensor(format!("{sp}cs_out"), f32t, &[qkv, 3]);
        let cs_ckpt = gb.add_persistent_tensor(format!("{sp}cs_ckpt"), f32t, &[qkv, 3, t]);
        let q = gb.add_persistent_tensor(format!("{sp}q"), f32t, &[dl, hv, t]);
        let k = gb.add_persistent_tensor(format!("{sp}k"), f32t, &[dl, hv, t]);
        let v = gb.add_persistent_tensor(format!("{sp}v"), f32t, &[dl, hv, t]);
        gb.add_node(
            "gaudium_gdn_prep",
            format!("{sp}gdn_prep"),
            &[qkvzs[j], conv_w, cs_in, conv_b, slots[j]],
            &[q, k, v, cs_out, cs_ckpt],
            &u32_params(&[2 | 16]),
        );
        qkv_s.push((q, k, v));
    }

    // 2. the gate of every row
    let a_log = gb.get_or_add_persistent_tensor(format!("{wpfx}A_log"), f32t, &[hvp]);
    let dt_bias = gb.get_or_add_persistent_tensor(format!("{wpfx}dt_bias"), f32t, &[hvp]);
    let eg = gb.add_persistent_tensor(format!("{wpfx}eg"), f32t, &[hvp, rows]);
    let beta = gb.add_persistent_tensor(format!("{wpfx}beta"), f32t, &[hvp, rows]);
    gb.add_node(
        "gaudium_gdn_gate",
        format!("{wpfx}gdn_gate"),
        &[ba, a_log, dt_bias],
        &[eg, beta],
        &[],
    );
    let egs = split(gb, eg, &[hvp, rows], 1, "eg");
    let betas = split(gb, beta, &[hvp, rows], 1, "beta");

    // 3. every slot's recurrence (its own state ring, one checkpoint per row)
    let gdn_guid = if fast_rows {
        "gaudium_gdn_f32v"
    } else {
        "gaudium_gdn_f32"
    };
    let mut os = Vec::with_capacity(widths.len());
    for (j, &t) in widths.iter().enumerate() {
        let sp = &spfx[j];
        let (q, k, v) = qkv_s[j];
        let s_in = gb.add_persistent_tensor(format!("{sp}S_in"), f32t, &[64, 256, hv, ns]);
        let s_out = gb.add_persistent_tensor(format!("{sp}S_out"), f32t, &[64, 256, hv]);
        let s_ckpt = gb.add_persistent_tensor(format!("{sp}S_ckpt"), f32t, &[64, 256, hv, t]);
        let o = gb.add_persistent_tensor(format!("{sp}o"), f32t, &[dl, hv, t]);
        gb.add_node(
            gdn_guid,
            format!("{sp}gdn"),
            &[s_in, q, k, v, egs[j], betas[j], slots[j]],
            &[o, s_out, s_ckpt],
            &u32_params(&[1 | 16]),
        );
        os.push(o);
    }

    // 4. the output norm and gate of every row
    append_gdn_post_groups(gb, spec, &os, qkvz, wpfx, widths)
}

/// Rows one call of the DeltaNet output norm covers in the batched steps: the kernel's build for
/// decode and verify rows takes at most this many (more rows get the prefill build, which
/// switches its function tables row by row). A slot is never split across calls, so a call stays
/// within this limit only while every slot's rows fit under it: a slot holds at most
/// [`SPEC_MAX_ROWS`] rows, hence the two are kept equal.
pub(crate) const GDN_POST_ROWS: u64 = SPEC_MAX_ROWS;

/// [lanes] Consecutive slots of `widths[j]` rows each, grouped into the calls of the output norm
/// (the verified rule: which slot opens a new call, and the rows of the call it lands in).
pub(crate) fn post_call_groups(widths: &[u64], limit: u64) -> Vec<std::ops::Range<usize>> {
    let mut groups: Vec<std::ops::Range<usize>> = Vec::new();
    let mut start = 0usize;
    let mut acc = 0u64;
    for (j, &w) in widths.iter().enumerate() {
        // (before the first slot there is no call to close)
        if j > 0 && crate::verified::ln_post_call_opens(acc, w, limit) {
            groups.push(start..j);
            start = j;
        }
        acc = crate::verified::ln_post_call_rows(acc, w, limit);
    }
    groups.push(start..widths.len());
    groups
}

/// [lanes] The output norm and gate of every slot's rows (`os[j]` = slot `j`'s recurrence
/// output, `widths[j]` rows; `qkvz` = every slot's projection rows in slot order): consecutive
/// slots are grouped into calls of at most [`GDN_POST_ROWS`] rows (each row is normed on its own)
/// -> `core {hv * dl, rows}`.
pub(crate) fn append_gdn_post_groups(
    gb: &mut GraphBuilder,
    spec: &ModelSpec,
    os: &[TensorId],
    qkvz: TensorId,
    wpfx: &str,
    widths: &[u64],
) -> TensorId {
    let hv = spec.gdn_v_heads;
    let dl = spec.gdn_v_dim;
    let f32t = SynDataType::Float;
    let rows = dspine::packed_rows(widths);
    let groups = post_call_groups(widths, GDN_POST_ROWS);
    let norm_w = gb.get_or_add_persistent_tensor(format!("{wpfx}norm_w"), f32t, &[dl]);
    let core = gb.add_persistent_tensor(format!("{wpfx}core"), SynDataType::Bf16, &[hv * dl, rows]);
    if groups.len() == 1 {
        let o_all = gb.add_intermediate(format!("{wpfx}o_all"), f32t, &[dl, hv, rows]);
        gb.op_concat(format!("{wpfx}o_cat"), os, o_all, 2);
        gb.add_node(
            "gaudium_gdn_post",
            format!("{wpfx}gdn_post"),
            &[o_all, qkvz, norm_w],
            &[core],
            &u32_params(&[0u32]),
        );
        return core;
    }
    let g_rows: Vec<u64> = groups
        .iter()
        .map(|g| dspine::packed_rows(&widths[g.clone()]))
        .collect();
    let qkvz_dim = spec.gdn_qkvz_dim();
    let zs: Vec<TensorId> = g_rows
        .iter()
        .enumerate()
        .map(|(i, &r)| gb.add_intermediate(format!("{wpfx}qkvz_g{i}"), SynDataType::Bf16, &[qkvz_dim, r]))
        .collect();
    gb.op_split(format!("{wpfx}qkvz_gsplit"), qkvz, &zs, 1);
    let mut cores = Vec::with_capacity(groups.len());
    for (i, g) in groups.iter().enumerate() {
        let r = g_rows[i];
        let o_g = gb.add_intermediate(format!("{wpfx}o_g{i}"), f32t, &[dl, hv, r]);
        gb.op_concat(format!("{wpfx}o_g{i}_cat"), &os[g.clone()], o_g, 2);
        let c = gb.add_intermediate(format!("{wpfx}core_g{i}"), SynDataType::Bf16, &[hv * dl, r]);
        gb.add_node(
            "gaudium_gdn_post",
            format!("{wpfx}gdn_post_g{i}"),
            &[o_g, zs[i], norm_w],
            &[c],
            &u32_params(&[0u32]),
        );
        cores.push(c);
    }
    gb.op_concat(format!("{wpfx}core_cat"), &cores, core, 1);
    core
}

/// Builds the speculative step graph for `t` verify rows over `nch` KV chunks.
///
/// `ns` = slots of the DeltaNet state rings (the widest step's rows), `drafter` = the device
/// drafter appended after the accept (None: verify + accept only, the host supplies `ids`).
pub fn build_spec_step_graph(
    spec: &ModelSpec,
    lmax: u64,
    nch: u64,
    t: u64,
    ns: u64,
    drafter: Option<&dspine::DSpineCfg>,
    elf_hashes: &[(String, String)],
) -> GraphBuilder {
    build_spec_step_graph_as(spec, lmax, nch, t, ns, drafter, elf_hashes, false)
}

/// [`build_spec_step_graph`], or (`sampled`) the step of a sampled request: every verify row
/// samples on the card at its own sequence index (row `i` -> index `cursor + i + 1`), and a
/// DSpine drafter walks coupled to that noise. `elf_hashes` must then include the sampler
/// kernels (and the coupled walk's).
#[allow(clippy::too_many_arguments)]
pub fn build_spec_step_graph_as(
    spec: &ModelSpec,
    lmax: u64,
    nch: u64,
    t: u64,
    ns: u64,
    drafter: Option<&dspine::DSpineCfg>,
    elf_hashes: &[(String, String)],
    sampled: bool,
) -> GraphBuilder {
    let kind = if drafter.is_some() { "ds" } else { "vf" };
    let fam = if sampled { "s" } else { "" };
    // [step] the replay form of the DeltaNet verify rows is a family of its own (other kernel,
    // other state buffers): its recipes carry an `r` in the name
    let gdn_replay = replay::enabled(elf_hashes);
    // [step] and so are the MME verify rows (`m`), the opt-in form that may leave K=0
    let gdn_mme = vmme::enabled(elf_hashes);
    let fam = if gdn_mme {
        format!("{fam}m")
    } else if gdn_replay {
        format!("{fam}r")
    } else {
        fam.to_string()
    };
    let mut vm_layers: Vec<vmme::VmLayer> = Vec::new();
    // [step] checkpoint form with the vector-scalar row kernel (same family name: same graph
    // but for the kernel, which the fingerprint records)
    let gdn_fast = elf_hashes.iter().any(|(k, _)| k == GDNV_ELF);
    let mut gb = GraphBuilder::new(format!("g_spec_{kind}{fam}_T{t}_C{nch}"));
    // The checkpointing DeltaNet layer builder below does not go through the K=0 layer builders
    // that select the weight precision, so select it for the whole step graph here.
    gb.set_fp8_weights(spec.fp8_weights);
    for (k, h) in elf_hashes {
        gb.record_kernel_elf_hash(k, h);
    }

    let table = gb.get_or_add_persistent_tensor(
        "embed_table",
        SynDataType::Bf16,
        &[spec.hidden, spec.vocab],
    );
    let ids = gb.add_persistent_tensor("ids", SynDataType::Int32, &[t]);
    let cursor = gb.add_persistent_tensor("cursor", SynDataType::Int32, &[1]);
    let rope_c = gb.get_or_add_persistent_tensor("rope_c", SynDataType::Float, &[128, lmax]);
    let rope_s = gb.get_or_add_persistent_tensor("rope_s", SynDataType::Float, &[128, lmax]);
    // [gate] a gated step (greedy family of a DSpine drafter with `gate`): `a_in` = [the state
    // slot, the valid rows, ..] (`dspine::GATE_WORDS`), and the recurrent kernels skip the rows
    // past the valid ones
    let gate = !sampled && drafter.is_some_and(|d| d.gate.is_some());
    let slot = if spec.n_linear_layers() > 0 {
        Some(gb.add_persistent_tensor(
            "a_in",
            SynDataType::Int32,
            &[if gate { dspine::GATE_WORDS } else { 1 }],
        ))
    } else {
        None
    };

    let mut x = gb.add_persistent_tensor("x0", SynDataType::Bf16, &[spec.hidden, t]);
    gb.op_gather_bf16("embed", table, ids, x, 1);

    let mut h_pre: Option<TensorId> = None;
    let mut layer_out: Vec<TensorId> = Vec::with_capacity(spec.n_layers as usize);
    let n_layers = spec.n_layers as usize;
    for l in 0..n_layers {
        let lpfx = format!("L{l}_");
        let (next_w, next_h) = if l + 1 < n_layers {
            (format!("L{}_w_in", l + 1), format!("L{}_h", l + 1))
        } else {
            ("w_final".to_string(), "h_final".to_string())
        };
        let wnext = Some((next_w.as_str(), next_h.as_str()));
        let (out_x, next_hid) = if spec.is_full_attention_layer(l) {
            append_attn_layer(
                &mut gb, spec, x, h_pre, cursor, rope_c, rope_s, &lpfx, t, nch, true, wnext,
            )
        } else if gdn_mme {
            vmme::append_linear_layer_vmme(
                &mut gb,
                spec,
                x,
                h_pre,
                slot.expect("a_in declared for hybrid models"),
                &lpfx,
                t,
                ns,
                wnext,
                &mut vm_layers,
            )
        } else if gdn_replay {
            replay::append_linear_layer_replay(
                &mut gb,
                spec,
                x,
                h_pre,
                slot.expect("a_in declared for hybrid models"),
                cursor,
                &lpfx,
                t,
                ns,
                wnext,
            )
        } else {
            append_linear_layer_ckpt(
                &mut gb,
                spec,
                x,
                h_pre,
                slot.expect("a_in declared for hybrid models"),
                &lpfx,
                t,
                ns,
                wnext,
                gdn_fast,
            )
        };
        x = out_x;
        h_pre = next_hid;
        layer_out.push(out_x);
    }

    let h_final = h_pre.expect("fused final norm produced by last layer");
    let logits = crate::engine::lm_head::add_lm_head(&mut gb, spec, h_final, t, "logits", true);
    let tokens = if sampled {
        let at = crate::engine::sampler::SamplerAt {
            base: cursor,
            off: 1,
            role: 0,
        };
        crate::engine::sampler::append_sampler(&mut gb, logits, spec.vocab, t, &at, "tokens")
    } else {
        let tokens = gb.add_persistent_tensor("tokens", SynDataType::Int32, &[1, t]);
        gb.op_argmax_bf16("argmax", logits, tokens, 0);
        tokens
    };

    // chain tables: parent[t] = t - 1, depth[t] = t (bound to the shared iota buffers)
    let parent = gb.get_or_add_persistent_tensor("sp_parent", SynDataType::Int32, &[t]);
    let depth = gb.get_or_add_persistent_tensor("sp_depth", SynDataType::Int32, &[t]);
    // [gate] the accept of a gated step takes no draft from a row that was not computed, and
    // its accepted row goes to the drafter's walk, which writes `a_out` = [it, the valid rows]
    let a_out = gb.add_persistent_tensor(
        if gate { dspine::GATE_ACCEPTED } else { "a_out" },
        SynDataType::Int32,
        &[1],
    );
    let cursor_out = gb.add_persistent_tensor("cursor_out", SynDataType::Int32, &[1]);
    let emitted = gb.add_persistent_tensor("emitted", SynDataType::Int32, &[t]);
    let fix_out = gb.add_persistent_tensor("fix_out", SynDataType::Int32, &[2]);
    if gate {
        let a_in = slot.expect("a gated step is a hybrid model's");
        gb.add_node(
            "gaudium_accept_tn",
            "accept",
            &[ids, tokens, cursor, parent, depth, a_in],
            &[a_out, cursor_out, emitted, fix_out],
            &[],
        );
    } else {
        gb.add_node(
            "gaudium_accept_t",
            "accept",
            &[ids, tokens, cursor, parent, depth],
            &[a_out, cursor_out, emitted, fix_out],
            &[],
        );
    }
    // [step] MME verify rows: the step's one state update per DeltaNet layer
    if gdn_mme {
        vmme::append_commits(&mut gb, spec, &vm_layers, a_out, t);
    }

    if let Some(dc) = drafter {
        let taps: Vec<TensorId> = dc.taps.iter().map(|&l| layer_out[l]).collect();
        dspine::append_step_drafter(
            &mut gb, spec, dc, &taps, t, cursor, depth, tokens, a_out, cursor_out, lmax, sampled,
        );
        if let Some(lt) = dc.lookup_tail(gate) {
            dspine::append_lookup_tail(&mut gb, &lt, ids, cursor, a_out, lmax, gate);
        }
    }
    gb
}

/// The step graph of a runtime's device drafter: DFlash2 extends the verify-only graph itself
/// (`dflash2::build_step_graph`); every other case is [`build_spec_step_graph`].
#[allow(clippy::too_many_arguments)]
fn build_step_graph_for(
    spec: &ModelSpec,
    lmax: u64,
    nch: u64,
    t: u64,
    ns: u64,
    drafter: Option<&dspine::DSpineCfg>,
    dflash2: Option<&dflash2::DFlash2Cfg>,
    elf_hashes: &[(String, String)],
    sampled: bool,
) -> GraphBuilder {
    match dflash2 {
        Some(dc) => dflash2::build_step_graph_as(spec, dc, lmax, nch, t, ns, elf_hashes, sampled),
        None => build_spec_step_graph_as(spec, lmax, nch, t, ns, drafter, elf_hashes, sampled),
    }
}

// ============================================================================
// Runtime
// ============================================================================

struct StepRecipe {
    recipe: CompiledRecipe,
    launches: [PreparedLaunch; 2],
    /// [taps] the launches of the second pair of four (`None` without step taps): the same
    /// bindings, with the tapped tensors' third and fourth buffers.
    launches_b: Option<[PreparedLaunch; 2]>,
}

/// Per-request speculative decode statistics.
#[derive(Debug, Clone, Default)]
pub struct SpecStats {
    pub launches: u64,
    pub emitted: u64,
    /// `hist[a]` = launches that accepted exactly `a` drafts.
    pub accept_hist: Vec<u64>,
    /// `verified[i]` = launches whose verify covered draft position `i`.
    pub verified: Vec<u64>,
    pub widths: BTreeMap<u64, u64>,
    /// Host wall time split over the request: `[launch enqueue, wait for the step, read back]` ms.
    pub host_ms: [f64; 3],
    /// Time spent after the last token waiting for a step that was enqueued ahead of the stop.
    pub drain_ms: f64,
}

impl SpecStats {
    /// The statistics of a request that verifies `kmax` drafts a launch at most.
    pub fn of_width(kmax: usize) -> Self {
        Self { accept_hist: vec![0; kmax + 1], verified: vec![0; kmax], ..Self::default() }
    }

    /// One launch verified `k` drafts and accepted the first `accepted`.
    // TODO(rusty-bends-overhaul): accepted <= k <= the request's width.
    pub fn verified_launch(&mut self, k: usize, accepted: usize) {
        self.launches += 1;
        self.accept_hist[accepted] += 1;
        self.verified.iter_mut().take(k).for_each(|v| *v += 1);
        *self.widths.entry(k as u64).or_insert(0) += 1;
    }

    /// Drafts made and drafts accepted.
    pub fn drafts(&self) -> (u64, u64) {
        let made = self.widths.iter().map(|(k, n)| k * n).sum();
        (made, self.accept_hist.iter().zip(0u64..).map(|(n, a)| n * a).sum())
    }

    /// `P(draft i accepted | draft i verified)` per draft position.
    pub fn accept_per_pos(&self) -> Vec<f64> {
        let mut out = Vec::new();
        for (i, &n) in self.verified.iter().enumerate() {
            if n == 0 {
                break;
            }
            let hits: u64 = self.accept_hist.iter().skip(i + 1).sum();
            out.push(hits as f64 / n as f64);
        }
        out
    }
}

/// Speculative decoding state of a loaded engine: step recipes, the drafter, and the HBM it owns.
///
/// Built in three phases around the engine's allocation seal: [`SpecRuntime::prepare`] (graphs,
/// eager recipes, exact byte needs), [`SpecRuntime::allocate`] (arenas, before the seal) and
/// [`SpecRuntime::finish`] (uploads and launch descriptors, after the seal).
pub struct SpecRuntime {
    cfg: SpecConfig,
    /// Verify widths in rows (`K + 1`), widest first; always ends with the 1-row fallback.
    widths: Vec<u64>,
    ns: u64,
    lmax: u64,
    elf_hashes: Vec<(String, String)>,
    drafter: Option<dspine::DSpine>,
    /// The DFlash2 drafter (`SpecMethod::DFlash2`); at most one device drafter is loaded.
    dflash2: Option<dflash2::DFlash2>,
    /// Training-free layer-skip self-drafter (`SpecMethod::LayerSkip`, issue #293).
    layer_skip: Option<layer_skip::LayerSkipRt>,
    steps: HashMap<(u64, u64), StepRecipe>,
    pending_steps: HashMap<(u64, u64), CompiledRecipe>,
    /// Step recipes of sampled requests (the on-card sampler in the verify); empty maps and
    /// `sampled_steps == false` when this runtime cannot carry them.
    ssteps: HashMap<(u64, u64), StepRecipe>,
    pending_ssteps: HashMap<(u64, u64), CompiledRecipe>,
    sampled_steps: bool,
    /// `elf_hashes` plus the sampler kernels (and the coupled walk): the sampled family's.
    samp_elf_hashes: Vec<(String, String)>,
    /// [lanes] Kernels only the batched steps use (beside `elf_hashes`).
    lane_elf_hashes: Vec<(String, String)>,
    weight_specs: BTreeMap<String, u64>,
    /// The readout matrices the verify steps' and the drafter's recipes bind
    /// (`engine/lm_head.rs`): checked by the engine against the load's readout precision.
    bound_head: crate::engine::lm_head::BoundHead,
    kv_specs: BTreeMap<String, u64>,
    act_specs: BTreeMap<String, u64>,
    /// [share] Step buffers that live in the prefill scratch region instead of the step arena
    /// (`--draft-share-scratch`): the attention scores and probabilities of the verify rows,
    /// written and read inside one step launch. A step launch and a prefill tile launch never
    /// run at the same time on the one compute stream, and neither keeps anything in these
    /// buffers from one launch to the next.
    shared_specs: BTreeMap<String, u64>,
    addr: BTreeMap<String, u64>,
    /// Step taps: the tensors bound to a buffer of their own by launch (`nc_tap_slot`)
    /// (`engine/qwen3_insight.rs`).
    tap_names: Vec<String>,
    /// Step taps: the bytes of each buffer a core reads (placed in its room once allocated)
    tap_lens: ins_rt::CoreRead,
    kv_addr: Vec<(u64, u64)>,
    max_ws: u64,
    request_idx: usize,
    verbose: bool,
    pub last_stats: SpecStats,
    // --- mtptree ---
    mtp: Option<mtp::Mtp>,
    tree: Option<tree_step::TreeRt>,
    /// Prompt of the running request (the MTP prefill feeds each row its next token).
    prompt: Vec<i32>,
    /// [lookup] The prompt's tokens the lookup may match: -1 at image and video positions.
    history: Vec<i32>,
    /// [step] the step families run the DeltaNet verify rows in the replay form.
    gdn_replay: bool,
    /// [step] MME verify rows: the per-request conversion of the prefill's state blobs.
    vmconv: Option<vmme::VmConv>,
    /// [step] Launch times of the verify widths measured so far, `[greedy, sampled]` family:
    /// what a request's width policy starts from.
    width_cost: [TreeCost; 2],
    /// [area] The largest rows x KV chunks of a verify step: the plan holds the steps' buffers
    /// for it (`ds_step_in_area`). Without `--draft-full-rows`: the widest step at the full
    /// context, so every listed width runs at every chunk count.
    row_area: u64,
}

fn align256(n: u64) -> u64 {
    align_up(n.max(256), 256)
}

/// Step-recipe key of an MTP chain step that verifies `t` rows and drafts `kd` tokens for the
/// next step. The MTP drafts of a step are verified by the NEXT step, so with several verify
/// widths a step's draft count is chosen apart from its own rows. `kd == t - 1` (the fixed-width
/// step) is the plain row count, as for every other method.
fn mtp_step_key(t: u64, kd: u64) -> u64 {
    if kd + 1 == t {
        t
    } else {
        t | ((kd + 1) << 8)
    }
}

/// Drafts an MTP step that verifies `k` drafts produces when the width policy wants `want` next:
/// `want` itself when it is not wider than `k`, else the next listed width above `k` (a wider
/// choice is reached one listed width per step). So the step recipes of a width set are its
/// fixed-width steps plus one "widen" step per width, all compiled when the engine loads.
/// `ks` = the listed widths; `k == 0` is the 1-row fallback, which drafts nothing.
fn mtp_next_drafts(ks: &[u64], k: u64, want: u64) -> u64 {
    if k == 0 {
        0
    } else if want <= k {
        want
    } else {
        ks.iter()
            .copied()
            .filter(|&w| w > k && w <= want)
            .min()
            .unwrap_or(want)
    }
}

/// `(verify rows, drafts for the next step)` of a step-recipe key ([`mtp_step_key`]).
fn mtp_key_parts(key: u64) -> (u64, u64) {
    let t = key & 0xff;
    match key >> 8 {
        0 => (t, t.saturating_sub(1)),
        e => (t, e - 1),
    }
}

/// Step tensors bound by step parity or to engine-owned buffers rather than by their own name.
/// [share] Is `name` a step buffer that nothing reads after the launch that wrote it, large
/// enough to be worth sharing: the scores or the probabilities of a trunk attention layer's
/// verify rows (`L<layer>_scores`, `L<layer>_P`)?
fn is_step_transient(name: &str) -> bool {
    let Some(rest) = name.strip_prefix('L') else {
        return false;
    };
    let digits = rest.bytes().take_while(u8::is_ascii_digit).count();
    digits > 0 && matches!(&rest[digits..], "_scores" | "_P")
}

fn is_parity_tensor(name: &str) -> bool {
    matches!(
        name,
        "ids" | "next_ids" | "cursor" | "cursor_out" | "a_in" | "a_out" | "emitted"
    ) || name == dspine::LOOKUP_HIST_IN
        || name == dspine::LOOKUP_HIST_OUT
        || name.ends_with("_S_in")
        || name.ends_with("_S_ckpt")
        || name.ends_with("_cs_in")
        || name.ends_with("_cs_ckpt")
        || replay::is_parity_name(name)
        || vmme::is_parity_name(name)
}

/// [lanes] What one lane owns of the speculative runtime: its step buffers of both parities and
/// the drafter's context caches and context bound, by name.
#[derive(Debug, Clone, Default)]
pub struct SpecLane {
    pub addr: BTreeMap<String, u64>,
    pub ds: dspine::DSpineLane,
}

impl SpecRuntime {
    /// Rows of the widest verify launch (`sp_ids0` holds one `i32` id per row; 0: none).
    pub(super) fn verify_rows(&self) -> u64 {
        self.act_specs.get("sp_ids0").map_or(0, |b| b / 4)
    }

    /// Rows of the widest launch whose logits the readout copies: the widest verify, or a draft
    /// tree's full shape.
    pub(super) fn readout_rows(&self) -> u64 {
        let tree = self.tree.as_ref().map_or(0, |t| t.shape.n_nodes() as u64);
        self.verify_rows().max(tree)
    }

    /// Bytes of the verify launches' device logits buffer (0: none).
    pub(super) fn verify_logits_bytes(&self) -> u64 {
        self.act_specs.get("logits").copied().unwrap_or(0)
    }

    /// [lanes] Verify rows of a lane at its narrow and its wide width: the narrowest and the
    /// widest of this runtime's widths (a lanes load gives it the wide one only when the lanes'
    /// rings hold its rows).
    pub fn lane_rows(&self) -> (u64, u64) {
        // (the single-row width is every runtime's fallback, not a width asked for)
        let asked = || self.widths.iter().copied().filter(|&t| t > 1);
        let narrow = crate::core::lanes::lane_width(asked()).unwrap_or(1);
        (narrow, crate::core::lanes::lane_width_wide(asked()).unwrap_or(narrow))
    }

    /// Is this runtime's DeltaNet verify form the replay form (no per-row state copies)?
    pub fn replay_form(&self) -> bool {
        self.gdn_replay
    }

    /// [lanes] The buffers a lane owns, `(name, bytes)`: the step buffers of both parities, the
    /// drafter's context caches and its context bound.
    pub(super) fn lane_buffers(&self) -> Vec<(String, u64)> {
        let mut v = Vec::new();
        for p in 0..2 {
            for n in ["sp_ids", "sp_cur", "sp_a", "sp_emit"] {
                let name = format!("{n}{p}");
                if let Some(&b) = self.act_specs.get(&name) {
                    v.push((name, b));
                }
            }
        }
        for (n, &b) in &self.kv_specs {
            v.push((n.clone(), b));
        }
        if let Some(&b) = self.weight_specs.get("df_nofix") {
            v.push(("df_nofix".to_string(), b));
        }
        // the replay form: the update buffers of both parities and the first-step cursor
        if self.gdn_replay {
            for (n, &b) in &self.act_specs {
                if n.starts_with("sp_rp") {
                    v.push((n.clone(), b));
                }
            }
        }
        v
    }

    /// [lanes] A lane's share of this runtime at the addresses `addr` (by the names of
    /// [`Self::lane_buffers`]); its context bound starts as loaded (none).
    pub(super) fn lane_at(&self, addr: BTreeMap<String, u64>) -> SpecLane {
        let names = match (&self.drafter, &self.dflash2) {
            (Some(d), _) => d.lane_pool_names(),
            (None, Some(d)) => d.lane_pool_names(),
            (None, None) => self.mtp.as_ref().map_or_else(Vec::new, |m| m.lane_pool_names()),
        };
        let pool = names
            .into_iter()
            .filter_map(|n| addr.get(&n).map(|&a| (n, a)))
            .collect();
        SpecLane {
            addr,
            ds: dspine::DSpineLane {
                pool,
                ctx_floor: -1,
            },
        }
    }

    /// [lanes] Exchanges the active lane's buffers with `lane`'s.
    pub(super) fn swap_lane(&mut self, lane: &mut SpecLane) {
        for (name, a) in lane.addr.iter_mut() {
            if let Some(x) = self.addr.get_mut(name) {
                std::mem::swap(x, a);
            }
        }
        self.kv_addr = self
            .kv_specs
            .iter()
            .map(|(n, &b)| (self.addr[n], b))
            .collect();
        match (self.drafter.as_mut(), self.dflash2.as_mut()) {
            (Some(d), _) => d.swap_lane(&mut lane.ds),
            (None, Some(d)) => d.swap_lane(&mut lane.ds),
            (None, None) => {
                if let Some(m) = self.mtp.as_mut() {
                    m.swap_lane(&mut lane.ds);
                }
            }
        }
    }

    /// [lanes] The active lane's first-step cursor of the replay form (`None` in the checkpoint
    /// form).
    pub(super) fn lane_rp_first(&self) -> Option<u64> {
        self.gdn_replay
            .then(|| self.addr.get("sp_rp_first").copied())
            .flatten()
    }

    /// [lanes] Address of a step buffer of the active lane (`sp_ids0`, ...).
    pub(super) fn step_addr(&self, name: &str) -> u64 {
        self.addr[name]
    }

    /// [lanes] Keeps the active drafter pool's decoder RoPE tables aligned with `weights_addr`.
    pub(super) fn sync_rope(&mut self, weights: &BTreeMap<String, u64>) {
        if let Some(m) = self.mtp.as_mut() {
            m.sync_rope(weights);
        }
    }

    /// [lanes] Everything a batched step binds the same way for every slot: the runtime's own
    /// weights and buffers.
    pub(super) fn shared_addrs(&self) -> &BTreeMap<String, u64> {
        &self.addr
    }

    /// [lanes] Names the runtime binds as weights or tables (never a lane's).
    pub(super) fn is_weight(&self, name: &str) -> bool {
        self.weight_specs.contains_key(name)
    }

    /// The readout matrices this runtime's recipes bind (`engine/lm_head.rs`).
    pub(super) fn bound_head(&self) -> crate::engine::lm_head::BoundHead {
        self.bound_head
    }

    /// [lanes] The runtime's weights and tables (drafter weights, the step tables), which every
    /// slot of a batched step binds the same way.
    pub(super) fn weight_addrs(&self) -> Vec<(String, u64)> {
        self.addr
            .iter()
            .filter(|(n, _)| self.is_weight(n) && n.as_str() != "df_nofix")
            .map(|(n, &a)| (n.clone(), a))
            .collect()
    }

    /// [lanes] What the batched steps at the lanes' width are built from.
    pub(super) fn lane_graph(&self, per_lane_rope: bool) -> lanes::SpecLaneGraph {
        let with = |h: &[(String, String)]| [h, &self.lane_elf_hashes].concat();
        lanes::SpecLaneGraph {
            lmax: self.lmax,
            ns: self.ns,
            narrow: self.lane_rows().0,
            wide: self.lane_rows().1,
            draft: match (&self.drafter, &self.dflash2) {
                // (gated rows are single-stream: the lanes' steps keep the plain walk)
                (Some(d), _) => lanes::LaneDraft::DSpine(dspine::DSpineCfg {
                    gate: None,
                    gate_cut: dspine::GATE_CUT,
                    gate_width: false,
                    lookup: 0,
                    lookup_match: 0,
                    lookup_branch: crate::verified::LookupMode::LookTail,
                    gate_fresh: false,
                    lookup_check: false,
                    ..d.cfg.clone()
                }),
                (None, Some(d)) => lanes::LaneDraft::DFlash2(dflash2::DFlash2Cfg {
                    lookup: Default::default(),
                    ..d.cfg.clone()
                }),
                (None, None) => {
                    let m = self.mtp.as_ref().expect("speculative lanes have a drafter");
                    lanes::LaneDraft::Mtp {
                        kd: self.lane_rows().1 - 1,
                        nvd: m.nvd,
                    }
                }
            },
            per_lane_rope,
            hashes: with(&self.elf_hashes),
            samp_hashes: with(&self.samp_elf_hashes),
        }
    }

    pub fn gdn_slots(&self) -> u64 {
        self.ns
    }

    /// Slots of the DeltaNet recurrent-state buffers: one per verify row in the checkpoint form,
    /// a single state in the replay form (the conv-state rings keep [`Self::gdn_slots`]).
    pub fn gdn_state_slots(&self) -> u64 {
        if self.gdn_replay || self.vmconv.is_some() {
            1
        } else {
            self.ns
        }
    }

    /// Can a request of this runtime resume its prefill from held state (prefix reuse)? What each
    /// drafter keeps is stated here; the rule is the verified one. Every drafter's prefill rows are
    /// positional and written with the tile of their position: a block drafter's (DSpine, DFlash2)
    /// from the tile's rows, the MTP head's from those and the token after each, which a resumed
    /// prompt shares because a resume point lies strictly inside the shared rows
    /// (`pfx_reuse_within_common_prefix`). A draft tree is not validated for it.
    pub fn prefix_reuse_ok(&self) -> bool {
        let rows_by_tile = true;
        let other_state = self.tree.is_some();
        crate::verified::pc_draft_may_resume(rows_by_tile, other_state)
    }

    /// Does a prompt's rows copied from elsewhere (a tier's entry, another lane's rows) leave this
    /// runtime's drafter a context it may read? Rings travel with the copy, or the drafter starts
    /// at the floor it is given. DFlash2's linear context and the MTP head's rows (one per
    /// position, in no copy) have no floor: the drafter would draft from rows of another prompt
    /// (verification keeps the output exact, the drafts would be of no use).
    pub fn copied_rows_ok(&self) -> bool {
        self.mtp.is_none() && self.dflash2.as_ref().is_none_or(|d| d.cfg.ring > 0)
    }

    /// Rows of the drafter's context caches: a ring's rows, or one per context position; 0
    /// without a drafter that keeps context rows.
    pub fn context_rows(&self) -> u64 {
        match (&self.drafter, &self.dflash2) {
            (Some(d), _) => d.cfg.ctx_rows(self.lmax),
            (None, Some(d)) => d.cfg.ctx_rows(self.lmax),
            (None, None) => 0,
        }
    }

    pub fn max_ws(&self) -> u64 {
        self.max_ws
    }

    pub fn method_label(&self, temperature: f32) -> String {
        let ks: Vec<String> = self
            .widths
            .iter()
            .filter(|&&t| t > 1)
            .map(|t| (t - 1).to_string())
            .collect();
        let mode = if temperature > 0.0 {
            format!("T={temperature:.2}")
        } else {
            "greedy".to_string()
        };
        if let Some(tr) = &self.tree {
            let dv = self
                .mtp
                .as_ref()
                .filter(|m| m.nvd > 0)
                .map_or(String::new(), |m| format!(" draft-vocab {}", m.nvd));
            return format!(
                "{} {} BF16 {mode}{dv}",
                self.cfg.method_name(),
                tr.shape.name
            );
        }
        if let Some(m) = self.mtp.as_ref().filter(|m| m.nvd > 0) {
            return format!(
                "{} K={} BF16 {mode} draft-vocab {}",
                self.cfg.method_name(),
                ks.join(","),
                m.nvd
            );
        }
        // [step] the opt-in form that may leave K=0 is named in every report of a run
        let form = if self.vmconv.is_some() {
            " mme-verify"
        } else {
            ""
        };
        format!(
            "{} K={} BF16 {mode}{form}",
            self.cfg.method_name(),
            ks.join(",")
        )
    }

    /// The step graph of `t` rows over `nch` chunks for the MTP and tree methods (None: the
    /// chain graph of `build_spec_step_graph`).
    fn own_step_graph(
        &self,
        spec: &ModelSpec,
        nch: u64,
        t: u64,
        sampled: bool,
    ) -> Option<GraphBuilder> {
        // an MTP chain step's key may carry its draft count ([`mtp_step_key`])
        let (t, kd) = mtp_key_parts(t);
        let kd = |m: &mtp::Mtp| m.step_drafts(kd);
        if sampled {
            // tree steps are greedy-only; a sampled request of an MTP chain runs its own family
            return self.mtp.as_ref().filter(|_| self.tree.is_none()).map(|m| {
                mtp::build_chain_step_graph_kd(
                    spec,
                    self.lmax,
                    nch,
                    t,
                    kd(m),
                    self.ns,
                    m.nvd,
                    &self.samp_elf_hashes,
                    true,
                    &m.lookup,
                )
            });
        }
        if let Some(tr) = &self.tree {
            return Some(tree_step::build_step_graph(
                spec,
                self.lmax,
                nch,
                tr.shape_of(t),
                self.ns,
                self.mtp.as_ref().filter(|_| tr.mtp).map(|m| m.nvd),
                &self.elf_hashes,
            ));
        }
        self.mtp.as_ref().map(|m| {
            mtp::build_chain_step_graph_kd(
                spec,
                self.lmax,
                nch,
                t,
                kd(m),
                self.ns,
                m.nvd,
                &self.elf_hashes,
                false,
                &m.lookup,
            )
        })
    }

    /// The step graph of `t` rows over `nch` chunks, of the greedy or the sampled family.
    fn family_step_graph(
        &self,
        spec: &ModelSpec,
        nch: u64,
        t: u64,
        dcfg: Option<&dspine::DSpineCfg>,
        df2cfg: Option<&dflash2::DFlash2Cfg>,
        sampled: bool,
    ) -> GraphBuilder {
        let hashes = if sampled {
            &self.samp_elf_hashes
        } else {
            &self.elf_hashes
        };
        self.own_step_graph(spec, nch, t, sampled)
            .unwrap_or_else(|| {
                build_step_graph_for(
                    spec, self.lmax, nch, t, self.ns, dcfg, df2cfg, hashes, sampled,
                )
            })
    }

    /// The step graph `ensure_step_as` compiles on first use of a key (device-less
    /// pre-compilation of a context's later chunk counts).
    pub(super) fn lazy_step_graph(
        &self,
        spec: &ModelSpec,
        nch: u64,
        key: u64,
        sampled: bool,
    ) -> GraphBuilder {
        let dcfg = self.drafter.as_ref().map(|d| &d.cfg);
        let df2cfg = self.dflash2.as_ref().map(|d| &d.cfg);
        self.family_step_graph(spec, nch, key, dcfg, df2cfg, sampled)
    }

    /// The drafter's own recipes of KV chunk count `nch` that a request compiles on first use
    /// (device-less pre-compilation; `image`: the engine takes image input). Empty for drafters
    /// whose recipes do not depend on it here.
    pub(super) fn lazy_drafter_graphs(
        &self,
        spec: &ModelSpec,
        prefill_tile: u64,
        nch: u64,
        image: bool,
    ) -> Vec<GraphBuilder> {
        match &self.mtp {
            Some(m) => m.lazy_graphs(spec, self.lmax, prefill_tile, nch, image, &self.elf_hashes),
            None => Vec::new(),
        }
    }

    /// The drafter's context recipes a prefill tile `t` rows wide that reads `nch` chunks launches
    /// (`prefill_tile_hook`): the MTP head's at `(t, nch)` (and its image form), a block drafter's
    /// at `t` when it is narrower than the full tile (a tile that ends within one full tile of the
    /// context runs the pass at its own width). `--build-cache` compiles them for every tile key.
    pub(super) fn prefill_ctx_graphs(
        &self,
        spec: &ModelSpec,
        full_tile: u64,
        t: u64,
        nch: u64,
        image: bool,
    ) -> Vec<GraphBuilder> {
        let mut v = Vec::new();
        if self.mtp.is_some() {
            v.push(mtp::build_ctx_graph(spec, t, self.lmax, nch, &self.elf_hashes));
            if image {
                v.push(mtp::build_ctx_graph_image(spec, t, self.lmax, nch, &self.elf_hashes));
            }
        } else if t < full_tile {
            if let Some(d) = &self.dflash2 {
                v.push(dflash2::build_ctx_graph(spec, &d.cfg, t, self.lmax, &self.elf_hashes));
            } else if let Some(d) = &self.drafter {
                v.push(dspine::build_ctx_graph(spec, &d.cfg, t, self.lmax, &self.elf_hashes));
            }
        }
        v
    }

    /// [area] Does the step of key `key` run over `nch` KV chunks? A chain step's key is its
    /// rows, which stay inside the verify area the plan holds buffers for; the MTP and tree steps
    /// have no row limit by context length.
    pub(super) fn step_runs_at(&self, key: u64, nch: u64) -> bool {
        self.tree.is_some()
            || self.mtp.is_some()
            || crate::verified::ds_step_in_area(key, nch, self.row_area)
    }

    /// [lookup] Do the steps keep the request's token history (they have lookup rows)? Their
    /// tail writes one history element past the step's last row, and the history is one
    /// stream's.
    pub fn keeps_history(&self) -> bool {
        self.lookup_rows() > 0
    }

    /// [lookup] Prompt-lookup rows a step appends to the next block's ids.
    fn lookup_rows(&self) -> u64 {
        match (&self.drafter, &self.dflash2, &self.mtp) {
            (Some(d), ..) => d.cfg.lookup,
            (None, Some(d), _) => d.cfg.lookup.rows,
            (None, None, Some(m)) => m.lookup.rows,
            (None, None, None) => 0,
        }
    }

    /// [area] Do the widest steps stop before the full context (`--draft-full-rows`)?
    pub fn rows_limited(&self) -> bool {
        !self.step_runs_at(self.widths[0], self.lmax.div_ceil(KV_CHUNK).max(1))
    }

    fn step_keys(&self) -> Vec<u64> {
        // An MTP chain with several widths also runs its "widen" steps (`mtp_next_drafts`).
        let mut step_keys: Vec<u64> = self.widths.clone();
        if self.mtp.is_some() && self.tree.is_none() && self.lookup_rows() == 0 && self.widths.len() > 2 {
            let ks: Vec<u64> = self
                .widths
                .iter()
                .filter(|&&t| t > 1)
                .map(|t| t - 1)
                .collect();
            let kmax = ks.iter().copied().max().unwrap_or(0);
            for &k in &ks {
                let kd = mtp_next_drafts(&ks, k, kmax);
                if kd != k {
                    step_keys.push(mtp_step_key(k + 1, kd));
                }
            }
        }
        step_keys
    }

    pub(super) fn needs_draft_graph(&self, nch: u64) -> bool {
        self.mtp.as_ref().is_some_and(|m| m.needs_first_graph(nch))
    }

    pub(super) fn draft_graph(&self, spec: &ModelSpec, nch: u64) -> Option<GraphBuilder> {
        self.mtp.as_ref().map(|m| m.first_graph(spec, self.lmax, nch, &self.elf_hashes))
    }

    /// The verification graphs that a normal load leaves on disk or for first use.
    pub(super) fn deferred_steps(&self, max_chunks: u64) -> Vec<crate::engine::DecodeRecipe> {
        let keys = self.step_keys();
        let families: &[bool] = if self.sampled_steps { &[false, true] } else { &[false] };
        let mut jobs = Vec::new();
        for nch in crate::core::chunks::recipe_chunk_counts(max_chunks) {
            for &key in &keys {
                for &sampled in families {
                    let loaded = if sampled { &self.ssteps } else { &self.steps };
                    if self.step_runs_at(key, nch) && !loaded.contains_key(&(key, nch)) {
                        jobs.push(crate::engine::DecodeRecipe::Verify(key, nch, sampled));
                    }
                }
            }
        }
        jobs
    }

    /// Keys of the step recipes a load compiled (greedy family) and whether the sampled family
    /// exists.
    pub(super) fn loaded_step_keys(&self) -> (Vec<u64>, bool) {
        let mut keys: Vec<u64> = self.pending_steps.keys().map(|k| k.0).collect();
        keys.sort_unstable();
        keys.dedup();
        (keys, self.sampled_steps)
    }

    /// Seed verification is dormant for cold start, warmups and K=0 requests.
    pub(super) fn available(&self, params: &Qwen3GenParams) -> bool {
        !matches!(self.cfg.method, SpecMethod::DFusion)
            || params.dfusion.as_ref().is_some_and(|tap| tap.active)
    }

    /// Sampled requests run the speculative loop when this runtime has the sampled step family
    /// (a device drafter on chain steps, the sampler kernels present); with the host oracle or a
    /// draft tree they keep the non-speculative loop.
    pub fn handles_sampled(&self) -> bool {
        self.sampled_steps
    }

    /// [host picks] A host-picked request (penalties, `logit_bias`, a grammar) keeps this
    /// runtime's drafter: one step in flight, its rows read back and picked on the host
    /// (`host_chain_emit`), and the next step's inputs corrected where the host's tokens differ
    /// from the card's (`host_fix`). That needs a chain whose DeltaNet state the next step
    /// selects by the accepted row (the checkpoint and replay forms, or no DeltaNet layer) and a
    /// device drafter in the step recipe (DSpine, DFlash2). Draft trees, MTP chains, the
    /// layer-skip drafter, the host oracle, DFusion and MME verify rows (whose state update runs
    /// inside the launch) keep such requests at `K = 0`.
    pub fn verifies_host_picks(&self) -> bool {
        matches!(self.cfg.method, SpecMethod::DSpine { .. } | SpecMethod::DFlash2 { .. })
            && self.tree.is_none()
            && self.mtp.is_none()
            && self.layer_skip.is_none()
            && !vmme::enabled(&self.elf_hashes)
    }

    /// Its decode loop reads each emitted token's logits row out for log-probabilities: the
    /// chain verify loop, and the tree loop (the rows of the accepted path, `tree_step`).
    pub fn has_logprob_readout(&self) -> bool {
        true
    }

    /// `(address, bytes)` of every drafter context cache (valid after [`Self::allocate`]).
    pub(super) fn cache_regions(&self) -> Vec<(u64, u64)> {
        self.kv_addr.clone()
    }

    /// Row layout of the context cache `name`: the block drafters keep `{128, rows, 8}` bf16
    /// head-major caches (256 bytes per row), the MTP head a chunk-major one like the trunk's.
    fn cache_layout(&self, name: &str, bytes: u64, max_chunks: u64) -> request_reset::CacheLayout {
        if name.starts_with('D') {
            let heads = 8;
            request_reset::CacheLayout::HeadMajor {
                heads,
                rows: bytes / (heads * 256),
            }
        } else {
            request_reset::CacheLayout::ChunkMajor { chunks: max_chunks }
        }
    }

    /// The buffers behind `planned_bytes`, by name: `[weights, kv, activations]`.
    pub fn planned_maps(&self) -> [&BTreeMap<String, u64>; 3] {
        [&self.weight_specs, &self.kv_specs, &self.act_specs]
    }

    /// `[weights, kv, scratch]` bytes this module adds to the device plan.
    /// [share] Where each step buffer placed in the prefill scratch region starts (offsets from
    /// the region's base, in the order of `shared_specs`) and the bytes the buffers need: the
    /// verified layout (`ds_shared_at` / `ds_shared_end`) folded over them. The plan's need and
    /// the addresses [`Self::allocate`] gives both come from this one fold.
    fn shared_layout(&self) -> (Vec<u64>, u64) {
        use crate::verified::{ds_shared_at, ds_shared_end};
        let mut at = Vec::with_capacity(self.shared_specs.len());
        let mut end = 0u64;
        for &b in self.shared_specs.values() {
            let a = ds_shared_at(end);
            at.push(a);
            end = ds_shared_end(a, b);
        }
        (at, ds_shared_at(end))
    }

    /// [share] Bytes of the step buffers placed in the prefill scratch region (0: none).
    pub fn shared_bytes(&self) -> u64 {
        self.shared_layout().1
    }

    pub fn planned_bytes(&self) -> [u64; 3] {
        let sum = |m: &BTreeMap<String, u64>| m.values().map(|&b| align256(b)).sum::<u64>();
        [
            sum(&self.weight_specs),
            sum(&self.kv_specs),
            sum(&self.act_specs),
        ]
    }

    /// Phase 1 (device open, nothing allocated): validates the configuration, builds the sizing
    /// graphs, compiles the step recipes of the first KV chunk, and records exact byte needs.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn prepare(
        cfg: &SpecConfig,
        spec: &ModelSpec,
        kenv: &KernelEnv,
        trunk_elf_hashes: &[(String, String)],
        max_ctx: u64,
        max_chunks: u64,
        prefill_tile: u64,
        api: &Arc<SynapseApi>,
        cache: &RecipeCache,
        driver_version: &str,
        verbose: bool,
        sampler_on: bool,
        compile_all: bool,
        opts: &crate::engine::step_opts::StepOpts,
        streams: u64,
    ) -> Result<Self, String> {
        if cfg.draft_k.is_empty() {
            return Err("--draft-k needs at least one width".into());
        }
        let mut widths: Vec<u64> = Vec::new();
        for &k in &cfg.draft_k {
            if k == 0 || k + 1 > SPEC_MAX_ROWS {
                return Err(format!(
                    "--draft-k {k}: a speculative step verifies 1..={} drafts",
                    SPEC_MAX_ROWS - 1
                ));
            }
            if !widths.contains(&(k + 1)) {
                widths.push(k + 1);
            }
        }
        widths.sort_unstable_by(|a, b| b.cmp(a));
        widths.push(1);
        let t_max = widths[0];
        // [area] `--draft-full-rows R`: only steps of up to R rows run at every chunk count of
        // the context; a wider one runs while its rows x chunks stay within R x the context's
        // chunks, so the attention buffers of the verify rows (rows x context positions per
        // layer) are planned for R rows at the full context instead of the widest step's.
        // (a limit at or above the widest listed step is no limit)
        let full_rows = opts.draft_full_rows.unwrap_or(t_max).min(t_max);
        if full_rows == 0 {
            return Err("--draft-full-rows 0: at least one row".into());
        }
        let row_area = crate::verified::ds_verify_area(full_rows, max_chunks);
        // the chunk counts a step of `t` rows runs at end at the largest one with recipes
        let rows_chunks = |t: u64| {
            crate::core::chunks::recipe_chunks_within(
                crate::verified::ds_area_chunks(t, row_area, max_chunks),
                max_chunks,
            )
        };
        // (a listed width that fits no chunk count under the limit is never launched: a short
        // context, where one command line serves several models, is not a refused load)
        if verbose {
            for &t in widths
                .iter()
                .filter(|&&t| rows_chunks(t) == 0)
            {
                eprintln!(
                    "[gaudium] spec: --draft-full-rows {full_rows}: a step of {t} rows runs at no chunk count of this context ({max_chunks} chunks) and is left out"
                );
            }
        }
        if full_rows < t_max && !matches!(cfg.method, SpecMethod::DSpine { .. }) {
            return Err("--draft-full-rows: only the DSpine chain steps take a row limit by context length".into());
        }

        let mut extra: Vec<&str> = SPEC_VERIFY_ELFS.to_vec();
        let mut df2: Option<dflash2::DFlash2> = None;
        let drafter = match &cfg.method {
            SpecMethod::DFusion | SpecMethod::Oracle { .. } => None,
            SpecMethod::DFlash2 { draft_model } => {
                let mut d = dflash2::DFlash2::open(draft_model, spec)?;
                d.cfg.nvd = opts.draft_rows(spec.vocab, mtp::DV_TAIL)?;
                if verbose && d.cfg.nvd > 0 {
                    eprintln!(
                        "[gaudium] dflash2 drafter: draft vocabulary {} of {} rows",
                        d.cfg.nvd, spec.vocab
                    );
                }
                d.cfg.lookup = lookup::LookupOpts::of(opts, d.cfg.block)?;
                if !crate::verified::ds_width_in_step(t_max, d.cfg.block, d.cfg.lookup.rows) {
                    return Err(format!(
                        "--draft-k {}: the DFlash2 checkpoint drafts {} tokens per block{}",
                        t_max - 1,
                        d.cfg.block - 1,
                        if d.cfg.lookup.rows > 0 {
                            format!(" and {} lookup rows follow", d.cfg.lookup.rows)
                        } else {
                            String::new()
                        }
                    ));
                }
                // context caches: rings of the sliding window when the ring kernels are there
                let have_ring = dflash2::DFLASH2_RING_ELFS
                    .iter()
                    .all(|e| kenv.present_elfs.contains_key(*e))
                    && kenv.step_glue_hash().is_some()
                    && kenv.kernels_dir.join(crate::kernels::SPEC_GLUE).is_file();
                if opts.draft_ring == Some(true) && !have_ring {
                    return Err(format!(
                        "--draft-ring 1: the ring kernels ({}) or the glue libraries {} and {} are missing from the kernels directory",
                        dflash2::DFLASH2_RING_ELFS.join(", "),
                        crate::kernels::STEP_GLUE,
                        crate::kernels::SPEC_GLUE
                    ));
                }
                d.cfg.plan_context(
                    max_ctx,
                    prefill_tile.max(t_max),
                    opts.draft_ring.unwrap_or(have_ring),
                );
                if verbose && d.cfg.ring > 0 {
                    eprintln!(
                        "[gaudium] dflash2 drafter: context rings of {} rows (window {}) instead of {} rows per cache",
                        d.cfg.ring, d.cfg.window, max_ctx
                    );
                }
                extra.extend_from_slice(dflash2::DFLASH2_ELFS);
                // the head geometry's and the causal block's own kernels (after the context plan:
                // the causal ring kernel goes with a ring)
                extra.extend(d.cfg.extra_elfs());
                if d.cfg.lookup.rows > 0 {
                    extra.extend_from_slice(dspine::DSPINE_LOOKUPX_ELFS);
                }
                if d.cfg.ring > 0 {
                    extra.extend_from_slice(dflash2::DFLASH2_RING_ELFS);
                }
                df2 = Some(d);
                None
            }
            SpecMethod::DSpine { draft_model } => {
                let mut d = dspine::DSpine::open(draft_model, spec)?;
                let how = d.configure(spec, draft_model, opts)?;
                // context caches: rings of the sliding window when the ring kernels are there
                let have_ring = dspine::DSPINE_RING_ELFS
                    .iter()
                    .all(|e| kenv.present_elfs.contains_key(*e))
                    && kenv.step_glue_hash().is_some();
                if opts.draft_ring == Some(true) && !have_ring {
                    return Err(format!(
                        "--draft-ring 1: the ring kernels ({}) or the step glue library {} are missing from the kernels directory",
                        dspine::DSPINE_RING_ELFS.join(", "),
                        crate::kernels::STEP_GLUE
                    ));
                }
                d.cfg.plan_context(
                    max_ctx,
                    prefill_tile.max(t_max),
                    opts.draft_ring.unwrap_or(have_ring),
                );
                if verbose {
                    eprintln!("[gaudium] dspine drafter: {how}");
                    if d.cfg.ring > 0 {
                        eprintln!(
                            "[gaudium] dspine drafter: context rings of {} rows (window {}) instead of {} rows per cache",
                            d.cfg.ring, d.cfg.window, max_ctx
                        );
                    }
                }
                if !crate::verified::ds_width_in_step(t_max, d.cfg.block, d.cfg.lookup) {
                    return Err(format!(
                        "--draft-k {}: the DSpine checkpoint drafts {} tokens per block{}",
                        t_max - 1,
                        d.cfg.block - 1,
                        if d.cfg.lookup > 0 {
                            format!(" and {} lookup rows follow", d.cfg.lookup)
                        } else {
                            String::new()
                        }
                    ));
                }
                extra.extend_from_slice(dspine::DSPINE_ELFS);
                if d.cfg.lookup_x() {
                    extra.extend_from_slice(dspine::DSPINE_LOOKUPX_ELFS);
                } else if d.cfg.lookup > 0 {
                    extra.extend_from_slice(dspine::DSPINE_LOOKUP_ELFS);
                }
                if d.cfg.ring > 0 {
                    extra.extend_from_slice(dspine::DSPINE_RING_ELFS);
                }
                Some(d)
            }
            // --- mtptree ---
            SpecMethod::Mtp { tree, .. } => {
                if tree.is_some() && cfg.draft_k.len() != 1 {
                    return Err("--spec mtp --tree: one tree shape per engine".into());
                }
                if tree.is_some() && opts.draft_lookup.is_some_and(|l| l > 0) {
                    return Err("--draft-lookup: a draft tree's steps carry no lookup rows".into());
                }
                extra.extend(mtp::mtp_elfs(spec));
                if opts.draft_lookup.is_some_and(|l| l > 0) {
                    extra.extend_from_slice(dspine::DSPINE_LOOKUPX_ELFS);
                }
                if tree.is_some() {
                    extra.extend_from_slice(mtp::MTP_TREE_ELFS);
                }
                None
            }
            SpecMethod::OracleTree { .. } => None,
            SpecMethod::Assistant { .. } => {
                return Err(
                    "--spec assistant is the Gemma 4 family's drafter; this model family drafts with dspine, dflash2, mtp or layerskip"
                        .into(),
                )
            }
            SpecMethod::LayerSkip { .. } => {
                extra.extend_from_slice(layer_skip::LAYER_SKIP_ELFS);
                None
            }
        };
        let tree = tree_step::TreeRt::new(&cfg.method, spec)?;
        if tree.is_some() {
            extra.retain(|e| !SPEC_VERIFY_ELFS.contains(e));
            extra.extend(tree_step::tree_elfs(spec));
        }
        let mtp = match &cfg.method {
            SpecMethod::Mtp {
                tree: shape,
                draft_vocab,
                ..
            } => {
                // (the lookup rows are the last of the widest step's)
                let rows = opts.draft_lookup.unwrap_or(0);
                let block = crate::verified::ds_chain_block(t_max, rows);
                if !(crate::verified::ds_step_rows_fit(block, rows, t_max)
                    && crate::verified::ds_width_in_step(t_max, block, rows))
                {
                    return Err(format!(
                        "--draft-k {}: the widest step must have a draft beside its {rows} lookup rows",
                        t_max.saturating_sub(1)
                    ));
                }
                let mut m = mtp::Mtp::new(
                    spec,
                    shape.as_ref().map_or(block.saturating_sub(1), |s| s.spine() as u64),
                    *draft_vocab,
                    shape.as_ref(),
                )?;
                m.lookup = lookup::LookupOpts::of(opts, block)?;
                Some(m)
            }
            _ => None,
        };
        // [step] DeltaNet verify rows without per-row state checkpoints (chain steps only: a
        // draft tree keeps the checkpoint form). The replay kernel and its glue join the kernel
        // list of the step families, which is what selects the form in the graph builder.
        let gdn_replay = opts.gdn_verify == crate::engine::step_opts::GdnVerify::Replay
            && spec.n_linear_layers() > 0
            && tree.is_none();
        if gdn_replay {
            extra.push(replay::GDNR_ELF);
        }
        let gdn_mme = opts.gdn_verify == crate::engine::step_opts::GdnVerify::Mme
            && spec.n_linear_layers() > 0
            && tree.is_none();
        if gdn_mme {
            extra.extend_from_slice(&[vmme::VREC_ELF, vmme::VCOMMIT_ELF, vmme::RELAY_ELF]);
        }
        // checkpoint form: the vector-scalar row kernel when it is installed (or demanded)
        let have_fast = kenv.present_elfs.contains_key(GDNV_ELF) && kenv.step_glue_hash().is_some();
        let gdn_fast = spec.n_linear_layers() > 0
            && tree.is_none()
            && !gdn_replay
            && !gdn_mme
            && opts.gdn_fast_rows.unwrap_or(have_fast);
        if gdn_fast {
            extra.push(GDNV_ELF);
        }
        // [gate] gated verify rows: the recurrent kernels of the checkpoint form take the valid
        // rows beside the state slot
        let gate_on = drafter.as_ref().is_some_and(|d| d.cfg.gate.is_some());
        if gate_on {
            if spec.n_linear_layers() == 0 || gdn_replay || gdn_mme {
                return Err(
                    "--draft-gate: needs a hybrid model with checkpointed verify rows (not --gdn-verify replay / mme)"
                        .into(),
                );
            }
            extra.extend_from_slice(dspine::DSPINE_GATE_ELFS);
            if drafter.as_ref().is_some_and(|d| d.cfg.lookup_x()) {
                extra.push(dspine::DSPINE_LOOKUPX_GATE_ELF);
            }
        }
        // the `x` lookup kernels are the step glue library's too
        let lookup_chain = df2.as_ref().is_some_and(|d| d.cfg.lookup.rows > 0)
            || mtp.as_ref().is_some_and(|m| m.lookup.rows > 0);
        let lookup_x = lookup_chain || drafter.as_ref().is_some_and(|d| d.cfg.lookup_x());
        let keeps_history = lookup_chain || drafter.as_ref().is_some_and(|d| d.cfg.lookup > 0);
        let mut elf_hashes = trunk_elf_hashes.to_vec();
        let df2_ring = df2.as_ref().is_some_and(|d| d.cfg.ring > 0);
        let ring_ctx = df2_ring || drafter.as_ref().is_some_and(|d| d.cfg.ring > 0);
        if gdn_replay || gdn_fast || ring_ctx || gate_on || lookup_x {
            elf_hashes.push(kenv.step_glue_hash().ok_or_else(|| {
                format!(
                    "--gdn-verify replay / --gdn-fast-rows 1 / --draft-ring 1 / --draft-gate / --draft-lookup-match: the step glue library {} is missing from the kernels directory",
                    crate::kernels::STEP_GLUE
                )
            })??);
        }
        if df2_ring {
            elf_hashes.push(kenv.glue_hash(crate::kernels::SPEC_GLUE)?);
        }
        for (k, h) in kenv.fingerprint_hashes(&extra)? {
            if !elf_hashes.iter().any(|(n, _)| *n == k) {
                elf_hashes.push((k, h));
            }
        }

        // [lanes] the DFlash2 drafter over several lanes' blocks: its own convolution kernel
        let mut lane_elf_hashes = Vec::new();
        if streams > 1 && df2.is_some() {
            if !kenv.kernels_dir.join(crate::kernels::SPEC_GLUE).is_file() {
                return Err(format!(
                    "--parallel with a DFlash2 drafter: the speculation glue library {} is missing from the kernels directory",
                    crate::kernels::SPEC_GLUE
                ));
            }
            if !df2_ring {
                lane_elf_hashes.push(kenv.glue_hash(crate::kernels::SPEC_GLUE)?);
            }
            lane_elf_hashes.extend(
                kenv.fingerprint_hashes(dflash2::DFLASH2_LANE_ELFS)?
                    .into_iter()
                    .filter(|(k, _)| dflash2::DFLASH2_LANE_ELFS.contains(&k.as_str())),
            );
        }

        // The sampled step family: chain steps of a device drafter, when the engine carries the
        // on-card sampler. DSpine's sampled recipes walk coupled to the sampler's noise, so they
        // also need that kernel.
        let need_cwalk = drafter.is_some();
        let have_cwalk = kenv
            .present_elfs
            .contains_key(crate::engine::sampler::CWALK_ELF);
        let is_layerskip = matches!(cfg.method, SpecMethod::LayerSkip { .. });
        if is_layerskip && spec.n_linear_layers() > 0 && (gdn_replay || gdn_mme) {
            return Err(
                "--spec layerskip: needs checkpointed DeltaNet verify rows (not --gdn-verify replay / mme)"
                    .into(),
            );
        }
        let sampled_steps = sampler_on
            && tree.is_none()
            && (drafter.is_some() || df2.is_some() || mtp.is_some() || is_layerskip)
            && (!need_cwalk || have_cwalk);
        if verbose && sampler_on && need_cwalk && !have_cwalk {
            eprintln!(
                "[gaudium] spec: kernel {} is missing: sampled requests run non-speculatively",
                crate::engine::sampler::CWALK_ELF
            );
        }
        let mut samp_elf_hashes = elf_hashes.clone();
        if sampled_steps {
            let mut more: Vec<&str> = crate::engine::sampler::SAMPLER_ELFS.to_vec();
            if need_cwalk {
                more.push(crate::engine::sampler::CWALK_ELF);
            }
            for (k, h) in kenv.fingerprint_hashes(&more)? {
                if !samp_elf_hashes.iter().any(|(n, _)| *n == k) {
                    samp_elf_hashes.push((k, h));
                }
            }
        }

        let dcfg = drafter.as_ref().map(|d| &d.cfg);
        let df2cfg = df2.as_ref().map(|d| &d.cfg);
        let ns = t_max;
        let mut rt = Self {
            cfg: cfg.clone(),
            widths,
            ns,
            lmax: max_ctx,
            elf_hashes,
            drafter: None,
            dflash2: None,
            layer_skip: None,
            steps: HashMap::new(),
            pending_steps: HashMap::new(),
            ssteps: HashMap::new(),
            pending_ssteps: HashMap::new(),
            sampled_steps,
            samp_elf_hashes,
            lane_elf_hashes,
            weight_specs: BTreeMap::new(),
            bound_head: crate::engine::lm_head::BoundHead::default(),
            kv_specs: BTreeMap::new(),
            act_specs: BTreeMap::new(),
            shared_specs: BTreeMap::new(),
            addr: BTreeMap::new(),
            tap_names: Vec::new(),
            tap_lens: ins_rt::CoreRead::new(),
            kv_addr: Vec::new(),
            max_ws: 0,
            request_idx: 0,
            verbose,
            last_stats: SpecStats::default(),
            mtp,
            tree,
            prompt: Vec::new(),
            history: Vec::new(),
            gdn_replay,
            vmconv: None,
            width_cost: [TreeCost::default(), TreeCost::default()],
            row_area,
        };
        if gdn_mme {
            let r = vmme::build_conv_graph(spec, &rt.elf_hashes)
                .compile(Arc::clone(api), cache, driver_version)
                .map_err(|e| format!("compile the DeltaNet state conversion: {e}"))?;
            rt.max_ws = rt.max_ws.max(r.ws_size);
            rt.vmconv = Some(vmme::VmConv {
                recipe: r,
                launches: None,
            });
            if verbose {
                eprintln!(
                    "[gaudium] spec: DeltaNet verify rows on the MME (opt-in: streams may leave K=0 at near-ties of the logits)"
                );
            }
        }
        if gdn_replay {
            for (name, bytes) in replay::buffer_specs(spec, ns) {
                rt.act_specs.insert(name, bytes);
            }
            if verbose {
                eprintln!(
                    "[gaudium] spec: DeltaNet verify rows in the replay form (no per-row state checkpoints)"
                );
            }
        }
        if gdn_fast && verbose {
            eprintln!(
                "[gaudium] spec: DeltaNet verify rows with vector-loaded gate scalars (gaudium_gdn_f32v)"
            );
        }

        let ls_schedule = match &cfg.method {
            SpecMethod::LayerSkip { schedule } => Some(schedule.clone()),
            _ => None,
        };
        let mut ls_rt: Option<layer_skip::LayerSkipRt> = if let Some(ref sched) = ls_schedule {
            let (ls, ws) = layer_skip::LayerSkipRt::prepare(
                spec,
                sched,
                t_max,
                &rt.widths,
                max_ctx,
                max_chunks,
                compile_all,
                rt.sampled_steps,
                &rt.elf_hashes,
                &rt.samp_elf_hashes,
                api,
                cache,
                driver_version,
                verbose,
            )?;
            rt.max_ws = rt.max_ws.max(ws);
            Some(ls)
        } else {
            None
        };
        rt.layer_skip = ls_rt.take();
        if let Some(ref ls) = rt.layer_skip {
            let ls_cfg = ls.cfg.clone();
            let ls_blk = ls.blk;
            let ls_ns = ls.ns;
            let ls_hashes = rt.elf_hashes.clone();
            let ls_shashes = rt.samp_elf_hashes.clone();
            rt.absorb_specs(&layer_skip::build_d0_graph(
                spec, &ls_cfg, max_ctx, max_chunks, ls_blk, ls_ns, &ls_hashes, false,
            ));
            if ls_blk > 2 {
                rt.absorb_specs(&layer_skip::build_ds_graph(
                    spec, &ls_cfg, max_ctx, max_chunks, &ls_hashes, false,
                ));
            }
            if rt.sampled_steps {
                rt.absorb_specs(&layer_skip::build_d0_graph(
                    spec, &ls_cfg, max_ctx, max_chunks, ls_blk, ls_ns, &ls_shashes, true,
                ));
                if ls_blk > 2 {
                    rt.absorb_specs(&layer_skip::build_ds_graph(
                        spec, &ls_cfg, max_ctx, max_chunks, &ls_shashes, true,
                    ));
                }
            }
        }
        if let Some(ls) = rt.layer_skip.take() {
            ls.register_specs(spec, &mut rt.weight_specs, &mut rt.act_specs);
            rt.layer_skip = Some(ls);
        }

        // Exact byte needs from the widest graphs (every dimension grows with T and nch).
        // [area] With a row limit by context length the widest step does not run at the last
        // chunk count: every listed width is sized at the largest chunk count it runs at (a
        // buffer's size is the largest any of them needs, `absorb_specs`).
        let sized: Vec<(u64, u64)> = if full_rows < t_max {
            rt.widths
                .iter()
                .map(|&t| (t, rows_chunks(t)))
                .filter(|&(_, nch)| nch > 0)
                .collect()
        } else {
            vec![(t_max, max_chunks)]
        };
        for &(t, nch) in &sized {
            let sizing = rt.family_step_graph(spec, nch, t, dcfg, df2cfg, false);
            rt.absorb_specs(&sizing);
            // The sampled family binds the same buffers; what it adds (the coupled walk's row
            // scales) is planned from its own widest graph.
            if rt.sampled_steps {
                rt.absorb_specs(&rt.family_step_graph(spec, nch, t, dcfg, df2cfg, true));
            }
        }
        if verbose && full_rows < t_max {
            eprintln!(
                "[gaudium] spec: verify rows by context length (rows up to tokens): {}",
                sized
                    .iter()
                    .map(|(t, nch)| format!("{t} up to {}", nch * KV_CHUNK))
                    .collect::<Vec<_>>()
                    .join(", ")
            );
        }
        if let Some(d) = &df2 {
            rt.absorb_specs(&dflash2::build_ctx_graph(
                spec,
                &d.cfg,
                prefill_tile,
                max_ctx,
                &rt.elf_hashes,
            ));
            rt.absorb_specs(&dflash2::build_block0_graph(
                spec,
                &d.cfg,
                max_ctx,
                &rt.elf_hashes,
            ));
            for i in 0..d.cfg.taps.len() {
                rt.act_specs
                    .insert(format!("df_tap{i}"), spec.hidden * prefill_tile * 2);
            }
        }
        // --- mtptree: the MTP head's own graphs, the tree tables, the path-move pair ---
        if let Some(m) = &rt.mtp {
            for g in m.sizing_graphs(spec, max_ctx, max_chunks, prefill_tile, &rt.elf_hashes) {
                rt.absorb_specs(&g);
            }
            mtp::reclassify(&mut rt.weight_specs, &mut rt.kv_specs, &mut rt.act_specs);
        }
        if rt.tree.is_some() {
            if let Some(g) = rt.own_step_graph(spec, max_chunks, 1, false) {
                rt.absorb_specs(&g);
            }
            tree_step::reclassify(&mut rt.weight_specs, &mut rt.act_specs);
            for name in ["sp_fix0", "sp_fix1"] {
                rt.act_specs.insert(name.into(), 2 * tree_step::FIXN * 4);
            }
        }
        if let Some(d) = &drafter {
            rt.absorb_specs(&dspine::build_ctx_graph(
                spec,
                &d.cfg,
                prefill_tile,
                max_ctx,
                &rt.elf_hashes,
            ));
            rt.absorb_specs(&dspine::build_block0_graph(
                spec,
                &d.cfg,
                max_ctx,
                &rt.elf_hashes,
                false,
            ));
            for i in 0..d.cfg.taps.len() {
                rt.act_specs
                    .insert(format!("df_tap{i}"), spec.hidden * prefill_tile * 2);
            }
        }
        // step-parity pairs, the chain tables, and the host-written first block
        let blk = drafter.as_ref().map_or(t_max, |d| d.cfg.step_ids()).max(t_max);
        let blk = df2.as_ref().map_or(blk, |d| d.cfg.step_ids().max(blk));
        for name in ["sp_ids0", "sp_ids1"] {
            rt.act_specs.insert(name.into(), blk * 4);
        }
        // prompt-lookup rows: the request's token history, one buffer per step parity
        if keeps_history {
            for name in ["sp_hist0", "sp_hist1"] {
                rt.act_specs.insert(name.into(), max_ctx * 4);
            }
        }
        for name in ["sp_a0", "sp_a1", "sp_cur0", "sp_cur1"] {
            rt.act_specs.insert(name.into(), 4);
        }
        // [gate] `a_in` / `a_out` = [state slot, valid rows, trusted rows, lookup rows]
        if gate_on {
            for name in ["sp_a0", "sp_a1"] {
                rt.act_specs.insert(name.into(), dspine::GATE_WORDS * 4);
            }
        }
        for name in ["sp_emit0", "sp_emit1"] {
            rt.act_specs.insert(name.into(), SPEC_MAX_ROWS * 4);
        }
        let iota = prefill_tile.max(SPEC_MAX_ROWS).max(blk);
        rt.weight_specs.insert("sp_parent".into(), iota * 4);
        rt.weight_specs.insert("sp_depth".into(), iota * 4);

        // Step recipes: decided by the verified core (`step_chunk_eager`). A small context
        // loads every chunk count here; a large context loads only the first chunk (hot for
        // short prompts) and the top chunk (to measure the largest workspace before the HBM
        // seal), leaving intermediate chunks on disk for first use (`ensure_step_as`). Each
        // deserialized 64-layer step recipe plus its prepared launches occupies ~11 MiB of
        // host RAM, so keeping 2..top-1 on disk avoids multi-GiB host-RAM overhead at startup
        // (`--build-cache` still compiles all of them to disk via `compile_all`).
        let t_steps = Instant::now();
        let (mut hits, mut built, mut left) = (0u64, 0u64, 0u64);
        // `(rows, chunk count, sampled family)`: the greedy steps, then the sampled ones.
        let families: &[bool] = if rt.sampled_steps {
            &[false, true]
        } else {
            &[false]
        };
        let step_keys = rt.step_keys();
        // [area] a chain step's key is its rows: the chunk counts it runs at
        let chain_keys = rt.tree.is_none() && rt.mtp.is_none();
        let top_chunks = |t: u64| {
            if chain_keys {
                rows_chunks(t)
            } else {
                max_chunks
            }
        };
        let mut jobs: Vec<(u64, u64, bool)> = Vec::new();
        for &sampled in families {
            for &t in &step_keys {
                let top = top_chunks(t);
                let small_all = top == max_chunks;
                for nch in crate::core::chunks::recipe_chunk_counts(max_chunks) {
                    if nch > top {
                        break;
                    }
                    if crate::verified::step_chunk_eager(nch, top, compile_all, small_all) {
                        jobs.push((t, nch, sampled));
                    } else {
                        left += 1;
                    }
                }
            }
        }
        // Cached recipes first, on several threads (the chain graphs are plain data; the MTP and
        // tree graphs are described by the runtime itself and are taken one by one).
        let chain = rt.tree.is_none() && rt.mtp.is_none();
        let mut cached: Vec<Option<CompiledRecipe>> = if chain {
            let (hashes, samp_hashes) = (&rt.elf_hashes, &rt.samp_elf_hashes);
            crate::synapse::graph::load_cached_parallel(
                jobs.len(),
                crate::synapse::graph::recipe_load_threads(),
                api,
                cache,
                driver_version,
                |i| {
                    let (t, nch, sampled) = jobs[i];
                    build_step_graph_for(
                        spec,
                        max_ctx,
                        nch,
                        t,
                        ns,
                        dcfg,
                        df2cfg,
                        if sampled { samp_hashes } else { hashes },
                        sampled,
                    )
                },
            )
            .into_iter()
            .zip(&jobs)
            .map(|(r, &(t, nch, _))| r.map_err(|e| format!("load spec step T={t} C={nch}: {e}")))
            .collect::<Result<_, String>>()?
        } else {
            jobs.iter().map(|_| None).collect()
        };
        for (i, &(t, nch, sampled)) in jobs.iter().enumerate() {
            let t0 = Instant::now();
            let r = match cached[i].take() {
                Some(r) => r,
                None => {
                    let gb = rt.family_step_graph(spec, nch, t, dcfg, df2cfg, sampled);
                    gb.compile(Arc::clone(api), cache, driver_version)
                        .map_err(|e| format!("compile spec step T={t} C={nch}: {e}"))?
                }
            };
            if r.from_cache {
                hits += 1;
            } else {
                built += 1;
            }
            if verbose && (!r.from_cache || nch == 1 || nch == top_chunks(t)) {
                eprintln!(
                    "[gaudium] recipe {} cache_hit={} ws={:.2} MiB ({:.2}s)",
                    r.name,
                    r.from_cache,
                    r.ws_size as f64 / (1024.0 * 1024.0),
                    t0.elapsed().as_secs_f64()
                );
            }
            if crate::verified::step_chunk_eager(nch, top_chunks(t), false, top_chunks(t) == max_chunks) {
                rt.max_ws = rt.max_ws.max(r.ws_size);
                if sampled {
                    rt.pending_ssteps.insert((t, nch), r);
                } else {
                    rt.pending_steps.insert((t, nch), r);
                }
            }
        }
        if verbose {
            eprintln!(
                "[gaudium] spec step recipes ({} families x {} step shapes x {} chunk counts): {hits} from the cache, {built} compiled, {left} left for first use ({:.2}s)",
                families.len(),
                step_keys.len(),
                crate::core::chunks::recipe_chunk_counts(max_chunks).len(),
                t_steps.elapsed().as_secs_f64()
            );
        }
        let mut drafter = drafter;
        if let Some(d) = &mut drafter {
            let ws = d.compile_eager(
                spec,
                max_ctx,
                prefill_tile,
                &rt.elf_hashes,
                api,
                cache,
                driver_version,
                verbose,
                rt.sampled_steps.then_some(rt.samp_elf_hashes.as_slice()),
            )?;
            rt.max_ws = rt.max_ws.max(ws);
        }
        rt.drafter = drafter;
        // [share] the verify rows' scores and probabilities leave the step arena for the
        // prefill scratch region. Whether a load may share is the verified core's
        // (`ds_share_allowed`): one stream, and steps whose shared buffers hold nothing between
        // launches, which is shown for the chain steps of a DSpine drafter.
        if opts.draft_share_scratch == Some(true) {
            let chain = rt.drafter.is_some() && rt.tree.is_none() && rt.mtp.is_none();
            if !crate::verified::ds_share_allowed(streams, chain) {
                return Err(if chain {
                    "--draft-share-scratch: one stream only (a lane may prefill while another decodes)"
                } else {
                    "--draft-share-scratch: only the DSpine chain steps share the prefill scratch"
                }
                .into());
            }
            let names: Vec<String> = rt
                .act_specs
                .keys()
                .filter(|n| is_step_transient(n))
                .cloned()
                .collect();
            for n in names {
                if let Some(b) = rt.act_specs.remove(&n) {
                    rt.shared_specs.insert(n, b);
                }
            }
            if verbose {
                eprintln!(
                    "[gaudium] spec: {} verify buffers ({:.2} GiB: attention scores and probabilities) share the prefill scratch region",
                    rt.shared_specs.len(),
                    rt.shared_bytes() as f64 / (1u64 << 30) as f64
                );
            }
        }
        if let Some(d) = &mut df2 {
            let ws = d.compile_eager(
                spec,
                max_ctx,
                prefill_tile,
                &rt.elf_hashes,
                api,
                cache,
                driver_version,
                verbose,
            )?;
            rt.max_ws = rt.max_ws.max(ws);
        }
        rt.dflash2 = df2;
        // --- mtptree ---
        if let Some(mut m) = rt.mtp.take() {
            let ws = m.compile_eager(
                spec,
                max_ctx,
                prefill_tile,
                &rt.elf_hashes,
                api,
                cache,
                driver_version,
                verbose,
            )?;
            rt.max_ws = rt.max_ws.max(ws);
            rt.mtp = Some(m);
        }
        Ok(rt)
    }

    /// Step taps: plans the further buffers of every tapped tensor of the verify steps (before the
    /// plan is summed).
    pub(super) fn add_tap_buffers(&mut self, w: &crate::engine::insight::Want) -> Result<(), String> {
        self.tap_lens = crate::engine::insight::plan_alternates(&w.tensors, &mut self.act_specs)
            .map_err(|e| format!("verify steps: {e}"))?;
        self.tap_names = w.tensors.clone();
        if self.layer_skip.is_some() {
            // the drafter's passes run the trunk's layers too: their rows of a tapped tensor go to
            // scratch of their own, never to a buffer a core may be reading
            for t in &w.tensors {
                let bytes = self.act_specs[t];
                self.act_specs.insert(layer_skip::draft_tap_name(t), bytes);
            }
        }
        Ok(())
    }

    /// Step taps: the verify steps' buffers by name.
    pub(super) fn tap_addr(&self) -> &BTreeMap<String, u64> {
        &self.addr
    }

    /// Sorts a graph's persistent tensors into this module's weight / KV / scratch needs. Tensors
    /// owned by the engine (trunk weights, trunk KV, the DeltaNet rings) and the parity-bound
    /// names are skipped.
    fn absorb_specs(&mut self, gb: &GraphBuilder) {
        let is_ls = self.layer_skip.is_some();
        for (name, _dt, _dims, bytes) in gb.persistent_tensor_specs() {
            self.bound_head.note(&name);
            if is_parity_tensor(&name)
                || (is_ls && layer_skip::is_bound_tensor(&name))
                || is_weight_or_table(&name)
                || crate::engine::sampler::is_sampler_param(&name)
                || (is_kv_tensor(&name) && name.starts_with('L'))
            {
                continue;
            }
            let map = if dspine::is_drafter_kv(&name) {
                &mut self.kv_specs
            } else if dspine::is_drafter_weight(&name)
                || dflash2::is_drafter_weight(&name)
                || name == dflash2::DV_HEAD
                || name == dflash2::DV_IDS
                || name == "sp_parent"
                || name == "sp_depth"
            {
                &mut self.weight_specs
            } else {
                &mut self.act_specs
            };
            let e = map.entry(name).or_insert(0);
            *e = (*e).max(bytes);
        }
    }

    /// Phase 2 (before the allocation seal): allocates exactly the planned arenas.
    /// `shared` = the base and size of the prefill scratch region, where the shared step
    /// buffers ([`Self::shared_bytes`]) are laid out.
    pub(super) fn allocate(&mut self, dev: &mut HpuDevice, shared: (u64, u64)) -> Result<(), String> {
        let [wb, kb, ab] = self.planned_bytes();
        let mut place = |specs: &BTreeMap<String, u64>,
                         bytes: u64,
                         cat: HbmCat,
                         label: &str,
                         addr: &mut BTreeMap<String, u64>|
         -> Result<(), String> {
            if bytes == 0 {
                return Ok(());
            }
            let mut arena = dev
                .alloc_arena(bytes, cat, label)
                .map_err(|e| format!("alloc {label}: {e}"))?;
            for (name, &b) in specs {
                let (a, _off) = arena
                    .suballoc(b.max(256), 256)
                    .map_err(|e| format!("{label} suballoc '{name}': {e}"))?;
                addr.insert(name.clone(), a);
            }
            Ok(())
        };
        let mut addr = BTreeMap::new();
        place(
            &self.weight_specs,
            wb,
            HbmCat::CatWeights,
            "spec_weights_arena",
            &mut addr,
        )?;
        place(
            &self.kv_specs,
            kb,
            HbmCat::CatKv,
            "spec_kv_arena",
            &mut addr,
        )?;
        place(
            &self.act_specs,
            ab,
            HbmCat::CatScratch,
            "spec_act_arena",
            &mut addr,
        )?;
        // [share] the shared buffers, one after the other from the region's base: where each
        // starts and ends, and whether they fit, are the verified core's (`ds_shared_at`,
        // `ds_shared_end`, `ds_shared_fits`). The need that is checked is the end of the same
        // layout the addresses are taken from.
        let (shared_at, shared_need) = self.shared_layout();
        if !crate::verified::ds_shared_fits(shared_need, shared.1) {
            return Err(format!(
                "the shared verify buffers need {} bytes, the prefill scratch region has {}",
                shared_need, shared.1
            ));
        }
        for (name, at) in self.shared_specs.keys().zip(shared_at) {
            addr.insert(name.clone(), shared.0 + at);
        }
        self.kv_addr = self.kv_specs.iter().map(|(n, &b)| (addr[n], b)).collect();
        // step taps: each buffer a core reads is placed in its room, in one window
        ins_rt::place(&self.tap_lens, &mut addr).map_err(|e| format!("verify steps: {e}"))?;
        self.addr = addr;
        Ok(())
    }

    /// The two parities' pools of a step launch, and with step taps the pools of the second pair
    /// of four launches (the tapped tensors' third and fourth buffers).
    #[allow(clippy::type_complexity)]
    fn step_pools(
        &self,
        weights_addr: &BTreeMap<String, u64>,
        kv_addr: &BTreeMap<String, (u64, u64)>,
        gdn_state: &BTreeMap<usize, GdnLayerState>,
    ) -> ([BTreeMap<String, u64>; 2], Option<[BTreeMap<String, u64>; 2]>) {
        let a = [self.step_pool(0, weights_addr, kv_addr, gdn_state), self.step_pool(1, weights_addr, kv_addr, gdn_state)];
        let b = (!self.tap_names.is_empty()).then(|| {
            let mut b = a.clone();
            for (p, pool) in b.iter_mut().enumerate() {
                ins_rt::bind(&self.tap_names, &self.addr, p, true, pool);
            }
            b
        });
        (a, b)
    }

    /// Binding pool of a step launch for step parity `p` (reads buffers `p`, writes `1 - p`).
    fn step_pool(
        &self,
        p: usize,
        weights_addr: &BTreeMap<String, u64>,
        kv_addr: &BTreeMap<String, (u64, u64)>,
        gdn_state: &BTreeMap<usize, GdnLayerState>,
    ) -> BTreeMap<String, u64> {
        let mut pool: BTreeMap<String, u64> = weights_addr.clone();
        for (k, &(v, _)) in kv_addr {
            pool.insert(k.clone(), v);
        }
        for (k, &v) in &self.addr {
            pool.insert(k.clone(), v);
        }
        let q = crate::verified::ln_lane_parity_next(p as u64) as usize;
        pool.insert("ids".into(), self.addr[&format!("sp_ids{p}")]);
        pool.insert("next_ids".into(), self.addr[&format!("sp_ids{q}")]);
        pool.insert("cursor".into(), self.addr[&format!("sp_cur{p}")]);
        pool.insert("cursor_out".into(), self.addr[&format!("sp_cur{q}")]);
        pool.insert("a_in".into(), self.addr[&format!("sp_a{p}")]);
        pool.insert("a_out".into(), self.addr[&format!("sp_a{q}")]);
        pool.insert("emitted".into(), self.addr[&format!("sp_emit{p}")]);
        if self.layer_skip.is_some() {
            pool.insert("tokens".into(), self.addr[&format!("sp_tok{q}")]);
        }
        // prompt-lookup rows: the token history alternates like the other step state
        if let (Some(&hi), Some(&ho)) = (
            self.addr.get(&format!("sp_hist{p}")),
            self.addr.get(&format!("sp_hist{q}")),
        ) {
            pool.insert(dspine::LOOKUP_HIST_IN.into(), hi);
            pool.insert(dspine::LOOKUP_HIST_OUT.into(), ho);
        }
        // --- mtptree: the tree steps' pending path move alternates like the other step state ---
        if let (Some(&fi), Some(&fo)) = (
            self.addr.get(&format!("sp_fix{p}")),
            self.addr.get(&format!("sp_fix{q}")),
        ) {
            pool.insert("tfix_in".into(), fi);
            pool.insert("tfix_out".into(), fo);
        }
        for (&l, st) in gdn_state {
            pool.insert(format!("L{l}_S_in"), st.s[p]);
            pool.insert(format!("L{l}_S_ckpt"), st.s[q]);
            pool.insert(format!("L{l}_cs_in"), st.cs[p]);
            pool.insert(format!("L{l}_cs_ckpt"), st.cs[q]);
        }
        ins_rt::bind(&self.tap_names, &self.addr, p, false, &mut pool);
        if self.gdn_replay {
            replay::bind(&mut pool, &self.addr, gdn_state, p);
        }
        if self.vmconv.is_some() {
            // The request's conversion wrote the matrix states into the buffer the prefill did
            // NOT leave its blobs in, so the matrix states alternate opposite to the step
            // parity (which the conv-state rings and the step scalars keep following).
            for (&l, st) in gdn_state {
                pool.insert(format!("L{l}_mS_in"), st.s[q]);
                pool.insert(format!("L{l}_mS_out"), st.s[p]);
            }
        }
        pool
    }

    /// Binds a compiled step recipe (greedy or sampled family) and prepares its two parity
    /// launches. `pools` = the binding pools of step parity 0 and 1 (`step_pool`): the same for
    /// every step recipe, so a caller installing many builds them once.
    fn install_step(
        &mut self,
        sampled: bool,
        key: (u64, u64),
        mut recipe: CompiledRecipe,
        dev: &HpuDevice,
        pools: &([BTreeMap<String, u64>; 2], Option<[BTreeMap<String, u64>; 2]>),
    ) -> Result<(), String> {
        recipe
            .bind_shared_workspace(dev)
            .map_err(|e| format!("bind {} ws: {e}", recipe.name))?;
        let prep_from = |pool: &BTreeMap<String, u64>, p: usize| -> Result<PreparedLaunch, String> {
            let exact = select_exact_bindings(&recipe, pool)?;
            recipe
                .prepare_launch(&exact)
                .map_err(|e| format!("prepare {} (parity {p}): {e}", recipe.name))
        };
        let launches = [prep_from(&pools.0[0], 0)?, prep_from(&pools.0[1], 1)?];
        let launches_b = match &pools.1 {
            Some(b) => Some([prep_from(&b[0], 0)?, prep_from(&b[1], 1)?]),
            None => None,
        };
        let map = if sampled {
            &mut self.ssteps
        } else {
            &mut self.steps
        };
        map.insert(key, StepRecipe { recipe, launches, launches_b });
        Ok(())
    }

    /// The trunk weight whose upload should keep chunk heads for [`Self::finish`] (a block
    /// drafter's cache keys hash samples of the checkpoint's BF16 `lm_head`), with their grid.
    pub(super) fn lm_heads_wanted(&self, spec: &ModelSpec) -> Option<(&'static str, usize, usize)> {
        self.drafter.as_ref().map(|_| {
            (
                dspine::lm_heads_source(spec),
                dspine::LM_HEADS_STEP,
                dspine::LM_HEADS_WIDTH,
            )
        })
    }

    /// Phase 3 (after the seal and the trunk upload): binds workspaces, uploads the tables and the
    /// drafter, and pre-validates the launches of the eager recipes. `lm_heads`: the samples
    /// [`Self::lm_heads_wanted`] asked the trunk upload for, when it took them.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn finish(
        &mut self,
        dev: &HpuDevice,
        spec: &ModelSpec,
        packer: &WeightPacker<'_>,
        stage: &mut PinnedBuf,
        cache_dir: Option<&std::path::Path>,
        weights_addr: &BTreeMap<String, u64>,
        kv_addr: &BTreeMap<String, (u64, u64)>,
        gdn_state: &BTreeMap<usize, GdnLayerState>,
        pf_cursor: u64,
        lm_heads: Option<&crate::synapse::upload::ChunkHeads>,
    ) -> Result<(), String> {
        let n = (self.weight_specs["sp_depth"] / 4) as i32;
        let depth: Vec<u8> = (0..n).flat_map(|i| i.to_le_bytes()).collect();
        let parent: Vec<u8> = (0..n).flat_map(|i| (i - 1).to_le_bytes()).collect();
        dev.upload_h2d_chunked(&depth, self.addr["sp_depth"], stage)
            .map_err(|e| format!("upload sp_depth: {e}"))?;
        dev.upload_h2d_chunked(&parent, self.addr["sp_parent"], stage)
            .map_err(|e| format!("upload sp_parent: {e}"))?;

        if let Some(mut d) = self.drafter.take() {
            let mut pool: BTreeMap<String, u64> = weights_addr.clone();
            for (k, &v) in &self.addr {
                pool.insert(k.clone(), v);
            }
            pool.insert("ctx_cursor".into(), pf_cursor);
            d.finish(
                dev,
                spec,
                packer,
                stage,
                cache_dir,
                &self.weight_specs,
                &self.addr,
                &pool,
                self.lmax,
                self.verbose,
                lm_heads,
            )?;
            self.drafter = Some(d);
        }
        if let Some(mut d) = self.dflash2.take() {
            let mut pool: BTreeMap<String, u64> = weights_addr.clone();
            for (k, &v) in &self.addr {
                pool.insert(k.clone(), v);
            }
            pool.insert("ctx_cursor".into(), pf_cursor);
            d.upload_draft_vocab(dev, spec, packer, stage, &self.addr)?;
            d.finish(
                dev,
                spec,
                stage,
                &self.weight_specs,
                &self.addr,
                &pool,
                self.lmax,
                self.verbose,
            )?;
            self.dflash2 = Some(d);
        }

        // --- mtptree: shape tables and the MTP head ---
        if let Some(tr) = &self.tree {
            for (name, vals) in tr.tables() {
                let Some(&a) = self.addr.get(&name) else {
                    continue;
                };
                let bytes: Vec<u8> = vals.iter().flat_map(|v| v.to_le_bytes()).collect();
                dev.upload_h2d_chunked(&bytes, a, stage)
                    .map_err(|e| format!("upload {name}: {e}"))?;
            }
        }
        if let Some(mut m) = self.mtp.take() {
            let mut pool: BTreeMap<String, u64> = weights_addr.clone();
            for (k, &(v, _)) in kv_addr {
                pool.insert(k.clone(), v);
            }
            for (k, &v) in &self.addr {
                pool.insert(k.clone(), v);
            }
            pool.insert("ctx_cursor".into(), pf_cursor);
            m.finish(
                dev,
                spec,
                packer,
                stage,
                &self.weight_specs,
                &self.addr,
                pool,
                self.verbose,
            )?;
            self.mtp = Some(m);
        }

        if let Some(vc) = self.vmconv.as_mut() {
            vc.finish(dev, gdn_state)?;
        }
        if let Some(mut ls) = self.layer_skip.take() {
            ls.finish(dev, stage, weights_addr, kv_addr, gdn_state, &self.addr)?;
            self.layer_skip = Some(ls);
        }
        let pending: Vec<((u64, u64), CompiledRecipe)> = self.pending_steps.drain().collect();
        let pools = self.step_pools(weights_addr, kv_addr, gdn_state);
        for (key, r) in pending {
            self.install_step(false, key, r, dev, &pools)?;
        }
        let pending: Vec<((u64, u64), CompiledRecipe)> = self.pending_ssteps.drain().collect();
        for (key, r) in pending {
            self.install_step(true, key, r, dev, &pools)?;
        }
        Ok(())
    }

    /// Target layers a block drafter's context reads (none without one).
    fn tap_layers(&self) -> &[usize] {
        match (&self.drafter, &self.dflash2) {
            (Some(d), _) => &d.cfg.taps,
            (None, Some(d)) => &d.cfg.taps,
            (None, None) => &[],
        }
    }

    /// Drafter tap rows a prefill tile carries when two tiles are in flight (the wavefront keeps
    /// a second set of them); `None`: this drafter's prefill hook reads buffers the two-tile
    /// loop does not duplicate, so its prompts stay with the single-tile loop.
    pub(super) fn wave_taps(&self) -> Option<usize> {
        if self.mtp.is_some() {
            return None;
        }
        Some(self.tap_layers().len())
    }

    /// [`Self::prefill_io`] for a tile on the wavefront's second buffer set: `taps` are that
    /// set's tap rows, in tap order.
    pub(super) fn prefill_io_set1(&self, l: usize, xin: u64, xout: u64, taps: &[u64]) -> (u64, u64) {
        let layers = self.tap_layers();
        let tap = |layer: usize| {
            layers
                .iter()
                .position(|&t| t == layer)
                .and_then(|i| taps.get(i).copied())
        };
        let xin = if l > 0 {
            tap(l - 1).unwrap_or(xin)
        } else {
            xin
        };
        (xin, tap(l).unwrap_or(xout))
    }

    /// Prefill routing for the drafter's target-layer taps: a tapped layer writes its output to
    /// the tap buffer and the next layer reads it from there.
    pub(super) fn prefill_io(&self, l: usize, xin: u64, xout: u64) -> (u64, u64) {
        if let Some(d) = &self.dflash2 {
            return d.prefill_io(&self.addr, l, xin, xout);
        }
        let Some(d) = &self.drafter else {
            return (xin, xout);
        };
        let tap = |layer: usize| {
            d.cfg
                .taps
                .iter()
                .position(|&t| t == layer)
                .map(|i| self.addr[&format!("df_tap{i}")])
        };
        let xin = if l > 0 {
            tap(l - 1).unwrap_or(xin)
        } else {
            xin
        };
        (xin, tap(l).unwrap_or(xout))
    }
}

// ============================================================================
// Engine hooks (the engine's private fields are visible here)
// ============================================================================

/// After a prefill tile's layers: zeroes the tap rows past the tile's own that may be undefined (the
/// padded rows of the routed-experts recipe), in the order of the compute stream. A context pass
/// may read every row of the tap buffers, of this tile or of a later one, and writes the K / V of
/// each into the context caches. A masked cache row must still be a finite number (0 x NaN in the
/// P x V GEMM), so no row with undefined contents stays in a tap buffer.
fn zero_padded_taps(eng: &Qwen3Engine, tile_len: u64) -> Result<(), String> {
    use crate::verified::{dt_pad_bytes, dt_pad_from};
    // an error below returns with zeroing launches queued: the request's error path drains every
    // stream before anything is freed or reused (`generate_cancellable`)
    let written = eng.moe_rx.undefined_end(tile_len, eng.prefill_tile);
    let row = eng.spec.hidden * 2;
    let bytes = dt_pad_bytes(tile_len, written, row);
    let Some(rt) = eng.specdec.as_ref().filter(|_| bytes > 0) else {
        return Ok(());
    };
    let taps = match (&rt.dflash2, &rt.drafter) {
        (Some(d), _) => d.cfg.taps.len(),
        (None, Some(d)) => d.cfg.taps.len(),
        (None, None) => 0,
    };
    for i in 0..taps {
        let addr = rt.addr[&format!("df_tap{i}")] + dt_pad_from(tile_len, written, row);
        eng.dev
            .zero_hbm_compute(addr, bytes)
            .map_err(|e| format!("zero the padded rows of drafter tap {i}: {e}"))?;
    }
    Ok(())
}

/// After the trunk layers of one prefill tile: the drafter's context K/V for the tile's rows.
pub(super) fn prefill_tile_hook(
    eng: &mut Qwen3Engine,
    pos: u64,
    tile_len: u64,
) -> Result<(), String> {
    // --- mtptree ---
    if eng.specdec.as_ref().is_some_and(|rt| rt.mtp.is_some()) {
        return mtp::prefill_tile(eng, pos, tile_len);
    }
    zero_padded_taps(eng, tile_len)?;
    let Qwen3Engine {
        specdec,
        dev,
        spec,
        cache,
        driver_version,
        ..
    } = eng;
    let Some(rt) = specdec.as_mut() else {
        return Ok(());
    };
    if let Some(d) = rt.dflash2.as_mut() {
        return d.launch_ctx(
            dev,
            spec,
            cache,
            driver_version,
            &rt.elf_hashes,
            rt.lmax,
            pos,
            tile_len,
            None,
        );
    }
    let Some(d) = rt.drafter.as_mut() else {
        return Ok(());
    };
    d.launch_ctx(
        dev,
        spec,
        cache,
        driver_version,
        &rt.elf_hashes,
        rt.lmax,
        pos,
        tile_len,
    )
}

/// [`prefill_tile_hook`] for a tile on the wavefront's second buffer set: the drafter's context
/// pass reads that set's tap rows and cursor (`over` = tensor name -> address).
pub(super) fn prefill_tile_hook_set1(
    eng: &mut Qwen3Engine,
    pos: u64,
    tile_len: u64,
    over: &BTreeMap<String, u64>,
) -> Result<(), String> {
    let Qwen3Engine {
        specdec,
        dev,
        spec,
        cache,
        driver_version,
        ..
    } = eng;
    let Some(rt) = specdec.as_mut() else {
        return Ok(());
    };
    if let Some(d) = rt.dflash2.as_mut() {
        return d.launch_ctx(
            dev,
            spec,
            cache,
            driver_version,
            &rt.elf_hashes,
            rt.lmax,
            pos,
            tile_len,
            Some(over),
        );
    }
    if rt.mtp.is_some() {
        return Err("the wavefront has no second buffer set for this drafter".into());
    }
    let Some(d) = rt.drafter.as_mut() else {
        return Ok(());
    };
    d.launch_ctx_over(
        dev,
        spec,
        cache,
        driver_version,
        &rt.elf_hashes,
        rt.lmax,
        pos,
        tile_len,
        Some(over),
    )
}

/// Start of a request: the prompt, for drafters whose prefill needs more than the tile's rows.
pub(super) fn begin_request(eng: &mut Qwen3Engine, prompt_ids: &[i32]) {
    // prompt-lookup rows: image and video positions carry -1 in the history, so no n-gram
    // matches inside an image span and none is ever proposed (the kernels cut a tail there)
    // (which prompt tokens are hidden is the verified core's rule, `ds_lookup_masks`; an id
    // below 0 in the tower's description means "this model has none" and equals no token)
    let pads: Option<(u64, u64)> = eng.vision.as_ref().map(|v| {
        let id = |t: i32| u64::try_from(t).unwrap_or(u64::MAX);
        (id(v.spec().image_token_id), id(v.spec().video_token_id))
    });
    let hidden = |t: i32| -> bool {
        match (pads, u64::try_from(t)) {
            (Some((image, video)), Ok(tok)) => crate::verified::ds_lookup_masks(tok, image, video),
            _ => false,
        }
    };
    if let Some(rt) = eng.specdec.as_mut() {
        if rt.mtp.is_some() {
            rt.prompt.clear();
            rt.prompt.extend_from_slice(prompt_ids);
        }
        if rt.keeps_history() {
            rt.history.clear();
            rt.history.extend(
                prompt_ids
                    .iter()
                    .map(|&t| if hidden(t) { -1 } else { t }),
            );
        }
    }
}

/// [lanes] A drafter's context or K/V cache (a lane's own).
pub(super) fn is_drafter_cache(name: &str) -> bool {
    dspine::is_drafter_kv(name) || mtp::is_mtp_kv(name)
}

/// [lanes] The first drafts of a lane's request (anchor = the prefill's token at `cursor`, right
/// after that prefill): at most `t - 1`.
pub(super) fn lane_block0(
    eng: &mut Qwen3Engine,
    first: i32,
    cursor: u64,
    t: usize,
    sampled: bool,
) -> Result<Vec<i32>, String> {
    let Qwen3Engine {
        specdec,
        dev,
        stage_io,
        ..
    } = eng;
    let rt = specdec.as_mut().expect("spec runtime");
    match (rt.drafter.as_mut(), rt.dflash2.as_mut()) {
        (Some(d), _) => d.launch_block0(dev, stage_io, first, cursor as i32, sampled),
        (None, Some(d)) => d.launch_block0(dev, stage_io, first, cursor as i32),
        (None, None) => Ok(mtp::first_block(eng, first, cursor, t)?.split_off(1)),
    }
}

/// Start of a request, after its prefix plan: tells a drafter that keeps its context in rings
/// the first position whose ring row is valid for this request (`floor`, from the verified
/// `pc_ring_flo`). A cold request reads from position 0.
pub(super) fn set_context_floor(eng: &mut Qwen3Engine, floor: u64) -> Result<(), String> {
    let Qwen3Engine {
        specdec,
        dev,
        stage_io,
        ..
    } = eng;
    let Some(rt) = specdec.as_mut() else {
        return Ok(());
    };
    match (rt.drafter.as_mut(), rt.dflash2.as_mut()) {
        (Some(d), _) => d.set_context_floor(dev, stage_io, floor),
        (None, Some(d)) => d.set_context_floor(dev, stage_io, floor),
        (None, None) => Ok(()),
    }
}

/// The drafter's context caches as `(row layout, address, bytes)`, for the request reset.
pub(super) fn request_caches(eng: &Qwen3Engine) -> Vec<(request_reset::CacheLayout, u64, u64)> {
    let Some(rt) = eng.specdec.as_ref() else {
        return Vec::new();
    };
    rt.kv_specs
        .keys()
        .zip(&rt.kv_addr)
        .map(|(name, &(addr, bytes))| (rt.cache_layout(name, bytes, eng.max_chunks), addr, bytes))
        .collect()
}

fn ensure_step(eng: &mut Qwen3Engine, t: u64, nch: u64) -> Result<(), String> {
    ensure_step_as(eng, false, t, nch)
}

/// Makes the step of `t` rows over `nch` chunks launchable (greedy or sampled family); a first
/// use of a chunk count that was not compiled at load compiles into the shared workspace.
fn ensure_step_as(eng: &mut Qwen3Engine, sampled: bool, t: u64, nch: u64) -> Result<(), String> {
    let rt = eng.specdec.as_ref().expect("spec runtime");
    let have = if sampled { &rt.ssteps } else { &rt.steps };
    if have.contains_key(&(t, nch)) {
        return Ok(());
    }
    // [area] the plan holds no buffers for a chain step outside the verify area
    if !rt.step_runs_at(t, nch) {
        return Err(format!(
            "spec step T={t} C={nch}: {} rows x chunks exceed the {} the plan holds verify buffers for",
            t * nch,
            rt.row_area
        ));
    }
    let t0 = Instant::now();
    let gb = eng.describe_decode_recipe(&crate::engine::DecodeRecipe::Verify(t, nch, sampled))?;
    let recipe = gb
        .compile(Arc::clone(eng.dev.api()), &eng.cache, &eng.driver_version)
        .map_err(|e| format!("compile spec step T={t} C={nch}: {e}"))?;
    let (name, from_cache) = (recipe.name.clone(), recipe.from_cache);
    let Qwen3Engine {
        specdec,
        dev,
        weights_addr,
        kv_addr,
        gdn_state,
        ..
    } = eng;
    let rt = specdec.as_mut().expect("spec runtime");
    let pools = rt.step_pools(weights_addr, kv_addr, gdn_state);
    rt.install_step(sampled, (t, nch), recipe, dev, &pools)?;
    if eng.verbose {
        eprintln!(
            "[gaudium] recipe {name} was not ready: the request waited {:.1} ms for it ({})",
            t0.elapsed().as_secs_f64() * 1000.0,
            if from_cache {
                "loaded from the recipe cache"
            } else {
                "compiled"
            }
        );
    }
    Ok(())
}

pub(super) fn write_i32s(eng: &mut Qwen3Engine, writes: &[(u64, &[i32])]) -> Result<(), String> {
    crate::engine::graph_shared::write_i32s(&eng.dev, &mut eng.stage_io, writes)
}

/// [lanes] One single-row step of the active lane over `nch` chunks with its step buffers of
/// parity `p` (the narrowest step, which drafts nothing), as a single stream steps near the end
/// of its context. `samp` = the lane's sampler parameters `(samp_f, samp_i)`; `tap_slot`: the
/// buffer of the tapped tensors the step writes (the lanes' turn, `ins_rt::launch_lanes`).
/// Returns the emitted tokens (a negative value ends the list).
pub(super) fn lane_single_row_step(
    eng: &mut Qwen3Engine,
    sampled: bool,
    p: usize,
    nch: u64,
    samp: (u64, u64),
    tap_slot: u64,
) -> Result<Vec<i32>, String> {
    ensure_step_as(eng, sampled, 1, nch)?;
    {
        let rt = eng.specdec.as_ref().expect("spec runtime");
        let mut pool = rt.step_pool(p, &eng.weights_addr, &eng.kv_addr, &eng.gdn_state);
        ins_rt::bind_slot(&rt.tap_names, &rt.addr, tap_slot, &mut pool);
        pool.insert(crate::engine::sampler::SAMP_F.into(), samp.0);
        pool.insert(crate::engine::sampler::SAMP_I.into(), samp.1);
        let step = if sampled {
            &rt.ssteps[&(1, nch)]
        } else {
            &rt.steps[&(1, nch)]
        };
        let exact = select_exact_bindings(&step.recipe, &pool)?;
        step.recipe
            .launch_checked(&eng.dev, &exact)
            .map_err(|e| format!("launch spec step (lane, T=1, C={nch}): {e}"))?;
    }
    // SAFETY: the compute stream belongs to `eng.dev`.
    unsafe { eng.dev.sync_stream(eng.dev.compute_stream()) }
        .map_err(|e| format!("sync spec step (lane, T=1): {e}"))?;
    let addr = eng.specdec.as_ref().expect("spec runtime").addr[&format!("sp_emit{p}")];
    read_i32s(eng, addr, 1)
}

pub(super) fn read_i32s(eng: &mut Qwen3Engine, addr: u64, n: usize) -> Result<Vec<i32>, String> {
    crate::engine::graph_shared::read_i32s(&eng.dev, &mut eng.stage_io, addr, n)
}

/// [host picks] Row `i` of the verify step at `cursor` read back (its logits at `addr_logits`)
/// and picked by `reader` (`Readout::pick`: penalties, `logit_bias` and the grammar's mask, then
/// greedy or the position's sample) as the request's generated token `index0 + i` at sequence
/// index `cursor + i + 1`; with its log-probability entry when the request asks.
fn host_pick_row(
    eng: &mut Qwen3Engine,
    reader: &mut super::direct::Readout<'_>,
    addr_logits: u64,
    cursor: u64,
    i: usize,
    index0: usize,
) -> Result<(i32, Option<crate::logprobs::TokenLogprob>), String> {
    let rb = eng.spec.vocab as usize * 2;
    if rb > eng.stage_io.len() {
        return Err(format!("host pick: a {rb}-byte row does not fit the {}-byte staging buffer", eng.stage_io.len()));
    }
    let pos = cursor + i as u64 + 1;
    let pos32 = u32::try_from(pos).map_err(|_| format!("host pick: position {pos} exceeds u32"))?;
    eng.dev
        .copy_d2h_pinned_sync(addr_logits + (i * rb) as u64, &mut eng.stage_io, rb)
        .map_err(|e| format!("host pick: read verify row {i} D2H: {e}"))?;
    let mut row: Vec<u16> = eng.stage_io.as_slice()[..rb]
        .as_chunks::<2>()
        .0
        .iter()
        .map(|&c| u16::from_le_bytes(c))
        .collect();
    eng.breaker_logits(&row, pos32)?;
    // (a forced token's fork record belongs to the K = 0 loop, which forced requests run)
    let mut scratch = Qwen3GenReport::default();
    // (`argmax` is read only by a request that is not host-picked)
    let c = reader.pick(&mut scratch, index0 + i, pos32, 0, &mut row)?;
    Ok((c.token, c.probabilities))
}

/// [host picks] The step buffers of one parity a host fix writes: the row the DeltaNet state
/// resumes from (`sp_a`), the cursor (`sp_cur`), the ids (`sp_ids`, row 0) and, with
/// prompt-lookup rows, the history (`sp_hist`: address and bytes).
pub(super) struct FixBufs {
    pub a: u64,
    pub cur: u64,
    pub ids: u64,
    pub hist: Option<(u64, u64)>,
}

impl FixBufs {
    /// The single stream's buffers of parity `q`.
    fn single(rt: &SpecRuntime, q: usize) -> Self {
        let hist = rt
            .addr
            .get(&format!("sp_hist{q}"))
            .map(|&h| (h, rt.act_specs.get(&format!("sp_hist{q}")).copied().unwrap_or(0)));
        Self {
            a: rt.addr[&format!("sp_a{q}")],
            cur: rt.addr[&format!("sp_cur{q}")],
            ids: rt.addr[&format!("sp_ids{q}")],
            hist,
        }
    }
}

/// [host picks] Corrects the inputs the card left for the next step (buffers `bufs`) to the
/// host's tokens `host` of the step at `cursor` (`fix` from [`host_fix`]): the row its DeltaNet
/// state resumes from, its cursor, its row 0, and, with prompt-lookup rows, the history the
/// host's tokens take (the token at sequence index `i` is history element `i`). The drafts the
/// card wrote after row 0 stay: a draft only proposes.
pub(super) fn write_host_fix(
    eng: &mut Qwen3Engine,
    bufs: FixBufs,
    (a, next_cursor, anchor): (u64, u64, i32),
    cursor: u64,
    host: &[i32],
) -> Result<(), String> {
    let a = [i32::try_from(a).map_err(|_| "host pick: row exceeds i32")?];
    let cur = [i32::try_from(next_cursor).map_err(|_| "host pick: cursor exceeds i32")?];
    let row0 = [anchor];
    let mut writes: Vec<(u64, &[i32])> = vec![(bufs.a, &a), (bufs.cur, &cur), (bufs.ids, &row0)];
    if let Some((h, bytes)) = bufs.hist {
        // TODO(rusty-bends-overhaul): the history write lies inside the history buffer.
        let (off, end) = host_hist_span(cursor, host.len() as u64)?;
        if end > bytes {
            return Err(format!("host pick: history bytes {off}..{end} past its {bytes}-byte buffer"));
        }
        writes.push((h + off, host));
    }
    write_i32s(eng, &writes)
}

/// [host picks] Byte span of the history elements the host's `n` tokens after the token at
/// `cursor` take (elements `cursor + 1 ..= cursor + n`).
fn host_hist_span(cursor: u64, n: u64) -> Result<(u64, u64), String> {
    let off = cursor.checked_add(1).and_then(|c| c.checked_mul(4));
    let end = off.and_then(|o| n.checked_mul(4).and_then(|b| o.checked_add(b)));
    off.zip(end).ok_or_else(|| "host pick: history offset overflows".to_string())
}

/// [gate] The drafts a step of width `k` may accept: the gate's bound on its valid rows
/// (`ds_accept_cap`) when the gate is on, else every draft it verifies.
fn accept_cap(gate_on: bool, gate_rows: u64, k: u64) -> u64 {
    if gate_on {
        crate::verified::ds_accept_cap(gate_rows, k + 1)
    } else {
        k
    }
}

/// [ghost] Reads the drafts of the step whose block of ids is at `ids_addr` (rows 1 ..= the
/// verified window, `ghost::rows`) and hands them to the request's tap. Observation only: a
/// read on the copy stream of ids no launch writes now.
#[allow(clippy::too_many_arguments)]
fn ghost_out(
    eng: &mut Qwen3Engine,
    tap: &crate::ghost::GhostTap,
    ids_addr: u64,
    width: u64,
    cap: u64,
    room: u64,
    blk: usize,
    before_report: bool,
) -> Result<(), String> {
    let rows = crate::ghost::rows(width, cap, room, blk as u64);
    if rows == 0 {
        return Ok(());
    }
    // (rows + 1 <= blk: the window ends inside the block, `ghost_rows_in_block`)
    let ids = read_i32s(eng, ids_addr, rows as usize + 1)?;
    tap.emit(&crate::ghost::GhostDraft {
        ids: ids[1..].to_vec(),
        width,
        before_report,
    });
    Ok(())
}

/// Result of the speculative decode phase, folded into the engine's report by the caller.
pub(super) struct SpecDecodeOut {
    pub decode_ms: f64,
    pub decode_tokens: usize,
    pub stopped_by_eos: bool,
    pub stopped_by_cancel: bool,
    pub stats: SpecStats,
}

/// Speculative decode phase: continues after the prefill produced `generated[0]` at position
/// `prompt_len`, with the DeltaNet state of the prompt in slot 0 of ring `gdn_parity`.
#[allow(clippy::too_many_arguments)]
pub(super) fn decode(
    eng: &mut Qwen3Engine,
    prompt_len: usize,
    params: &Qwen3GenParams,
    budget: &mut SequenceBudget,
    is_eos: &impl Fn(i32) -> bool,
    is_cancelled: &impl Fn() -> bool,
    on_token: &mut impl FnMut(i32),
    generated: &mut Vec<i32>,
    gdn_parity: usize,
) -> Result<SpecDecodeOut, String> {
    // A sampled request (only routed here when `handles_sampled`) launches the sampled step
    // family; everything else in this loop is the same.
    let sampled = params.temperature > 0.0;
    let check = sampled && params.sample_check;
    // [host picks] a penalised or constrained request: the host picks every emitted row
    let host_picks = params.host_picked();
    if host_picks && !eng.specdec.as_ref().is_some_and(|rt| rt.verifies_host_picks()) {
        return Err("internal: a host-picked request reached a speculative loop that does not verify host picks".into());
    }
    // --- mtptree: tree steps have their own loop ---
    if eng.specdec.as_ref().is_some_and(|rt| rt.tree.is_some()) {
        return tree_step::decode(
            eng,
            prompt_len,
            params,
            budget,
            is_eos,
            is_cancelled,
            on_token,
            generated,
            gdn_parity,
        );
    }
    if eng.dev.is_undrained() || eng.stage_io.is_empty() {
        return Err("speculative decode: device or staging buffer unavailable after an unconfirmed drain".into());
    }
    let t_decode = Instant::now();
    let first_tok = *generated.last().expect("prefill produced the first token");
    // [host picks] the request's penalty ledger and grammar as the prefill left them (its first
    // token committed), taken over by the shared per-position pick
    let mut reader = host_picks.then(|| {
        super::direct::Readout::resume(params, eng.spec.vocab, std::mem::take(&mut eng.pen), eng.gram.take())
    });
    let n0 = generated.len();
    let mut p = gdn_parity;
    let df2_fusion = dfusion_wave::BlockTap::attach(eng, params, first_tok)?;
    // [step] MME verify rows: the prefill left blobs in state buffer `p`; the steps read the
    // matrix layout, converted into the other buffer (see `step_pool`)
    if let Some(vc) = eng.specdec.as_ref().and_then(|rt| rt.vmconv.as_ref()) {
        vc.launch(&eng.dev, p)?;
    }
    let mut cursor = prompt_len as u64;
    let mut stats = SpecStats::default();
    let mut stopped_by_eos = false;
    let mut stopped_by_cancel = false;

    let (widths, blk, addr_tokens, tok_addrs, is_ls, oracle, fusion) = {
        let rt = eng.specdec.as_mut().expect("spec runtime");
        let fusion = if matches!(rt.cfg.method, SpecMethod::DFusion) {
            Some(params.dfusion.as_ref().filter(|tap| tap.active)
                .ok_or("a DFusion verifier needs a promoted head or K=0")?)
        } else {
            None
        };
        let oracle = match &rt.cfg.method {
            SpecMethod::DFusion => None,
            SpecMethod::Oracle { requests } => {
                Some(requests.get(rt.request_idx).cloned().ok_or_else(|| {
                    format!("oracle drafter: no stream for request {}", rt.request_idx)
                })?)
            }
            SpecMethod::DSpine { .. } | SpecMethod::DFlash2 { .. } => None,
            SpecMethod::Mtp { .. } | SpecMethod::OracleTree { .. } => None,
            SpecMethod::Assistant { .. } | SpecMethod::LayerSkip { .. } => None,
        };
        rt.request_idx += 1;
        let is_ls = rt.layer_skip.is_some();
        let addr_tokens = rt.addr.get("tokens").copied().unwrap_or(0);
        let tok_addrs = if is_ls {
            [rt.addr["sp_tok0"], rt.addr["sp_tok1"]]
        } else {
            [addr_tokens, addr_tokens]
        };
        (
            rt.widths.clone(),
            (rt.act_specs["sp_ids0"] / 4) as usize,
            addr_tokens,
            tok_addrs,
            is_ls,
            oracle,
            fusion,
        )
    };
    if lp_rt::wanted(params) {
        // every launch of this loop has at most `blk` rows
        lp_rt::loop_fits(eng, blk as u64)?;
    }
    let addr_logits = eng.specdec.as_ref().unwrap().addr["logits"];
    let logits_bytes = eng.specdec.as_ref().unwrap().verify_logits_bytes();
    let mut ks: Vec<u64> = widths.iter().filter(|&&t| t > 1).map(|t| t - 1).collect();
    // [step] a request may pin one of the engine's widths (width-policy measurements)
    if let Some(k) = params.force_draft_k.filter(|k| ks.contains(k)) {
        ks = vec![k];
    }
    // launch times of the widths measured by earlier requests of this engine (per step family)
    let mut policy = SignalPolicy::new(WidthPolicy::with_cost(
        &ks,
        eng.specdec.as_ref().unwrap().width_cost[usize::from(sampled)].clone(),
    ));
    // [area] rows x KV chunks a step may have
    let (row_area, max_chunks) = (eng.specdec.as_ref().unwrap().row_area, eng.max_chunks);
    let kmax = ks.iter().copied().max().unwrap_or(0) as usize;
    // a request may pin one of the engine's widths (measurement runs)
    let force_k = params.spec_k.filter(|k| ks.contains(k));
    // (the one-row step of an MTP chain runs neither the drafter nor the lookup tail)
    let one_row_tail = eng.specdec.as_ref().is_some_and(|rt| rt.mtp.is_none());
    // MTP chain: a step verifies drafts the step before it produced (the first block drafts the
    // widest), and the width chosen at its enqueue is also what IT drafts for the next step
    // (an MTP step's drafts follow the width chosen next; with lookup rows its block is fixed)
    let is_mtp = eng
        .specdec
        .as_ref()
        .is_some_and(|rt| rt.mtp.is_some() && rt.lookup_rows() == 0);
    let mut mtp_avail = kmax as u64;
    stats.accept_hist = vec![0; kmax + 1];
    stats.verified = vec![0; kmax];

    // Oracle drafts for the step whose row 0 is generated token index `n - 1`.
    let oracle_ids = |o: &OracleRequest, gen: &[i32]| -> Vec<i32> {
        let n = gen.len();
        let mut ids = vec![*gen.last().unwrap(); blk];
        for (j, slot) in ids.iter_mut().enumerate().skip(1) {
            let idx = n + j - 1;
            let mut d = o.stream.get(idx).copied().unwrap_or(0);
            if o.corrupt.contains(&idx) {
                d = if d == 0 { 1 } else { d - 1 };
            }
            *slot = d;
        }
        ids
    };

    // Step-parity scalars of the first step, and its ids.
    let (a_addr, cur_addr, ids_addr) = {
        let rt = eng.specdec.as_ref().unwrap();
        (
            rt.addr[&format!("sp_a{p}")],
            rt.addr[&format!("sp_cur{p}")],
            rt.addr[&format!("sp_ids{p}")],
        )
    };
    let mut first_ids: Vec<i32> = if is_ls {
        Vec::new()
    } else if let Some(tap) = fusion {
        tap.seed_chain(generated, blk)?
    } else if let Some(o) = &oracle {
        oracle_ids(o, generated)
    } else if eng.specdec.as_ref().is_some_and(|rt| rt.mtp.is_some()) {
        // --- mtptree: the MTP head's first block ---
        mtp::first_block(eng, first_tok, cursor, blk)?
    } else {
        let drafts = {
            let Qwen3Engine {
                specdec,
                dev,
                stage_io,
                ..
            } = eng;
            let rt = specdec.as_mut().unwrap();
            if let Some(d) = rt.dflash2.as_mut() {
                d.launch_block0(dev, stage_io, first_tok, cursor as i32)?
            } else {
                let d = rt.drafter.as_mut().expect("drafter");
                d.launch_block0(dev, stage_io, first_tok, cursor as i32, sampled)?
            }
        };
        if check {
            check_coupled_walk(eng, cursor as u32)?;
        }
        calibrate_drafter(eng)?;
        if df2_fusion.is_some() && drafts.len() != dfusion_wave::K as usize {
            return Err(format!(
                "DFusion DFlash2: block0 returned {} drafts, expected {}",
                drafts.len(),
                dfusion_wave::K
            ));
        }
        let mut ids = vec![first_tok];
        ids.extend_from_slice(&drafts);
        // (rows past the block: the last draft again, as the lookup kernel fills them when it
        // finds no match)
        let last = *ids.last().expect("the anchor");
        ids.resize(blk, last);
        ids
    };
    let df2_first_k = if let Some(block) = &df2_fusion {
        let cancelled = is_cancelled();
        stopped_by_cancel |= cancelled;
        let width = dfusion_wave::first_step_k(
            budget.remaining(), cancelled, eng.max_ctx, cursor, max_chunks, row_area,
        );
        block.first(&mut first_ids, first_tok, width)?;
        width
    } else {
        None
    };
    // prompt-lookup rows: the request's token history up to the first step's root, on the card
    // (the buffer the first step reads; every step's lookup tail rewrites the whole history
    // into the other one, so the host writes it once)
    let hist_addrs: Vec<u64> = eng
        .specdec
        .as_ref()
        .and_then(|rt| rt.addr.get(&format!("sp_hist{p}")).copied())
        .into_iter()
        .collect();
    if !hist_addrs.is_empty() {
        let mut hist: Vec<i32> = eng.specdec.as_ref().unwrap().history.clone();
        if hist.len() != prompt_len {
            return Err(format!(
                "prompt lookup: the history holds {} tokens for a prompt of {prompt_len}",
                hist.len()
            ));
        }
        hist.push(first_tok);
        let per = (eng.stage_io.as_slice().len() / 4).max(1);
        for &hist_addr in &hist_addrs {
            for (c, part) in hist.chunks(per).enumerate() {
                write_i32s(eng, &[(hist_addr + (c * per * 4) as u64, part)])?;
            }
        }
    }
    // [step] replay form: the first step replays nothing (its cursor equals `sp_rp_first`)
    let cur0_addr = eng
        .specdec
        .as_ref()
        .and_then(|rt| rt.addr.get("sp_rp_first").copied());
    let cur0 = [cursor as i32];
    // [gate] the first step runs every row: its block came from the ungated first-block recipe
    let gate_on = !sampled
        && eng
            .specdec
            .as_ref()
            .and_then(|rt| rt.drafter.as_ref())
            .is_some_and(|d| d.cfg.gate.is_some());
    let a0: &[i32] = if gate_on {
        &[0, dspine::GATE_ALL_ROWS, dspine::GATE_ALL_ROWS, 0]
    } else {
        &[0]
    };
    let mut ls_avail: u64 = 0;
    if is_ls {
        let tok0_arr = [first_tok];
        write_i32s(
            eng,
            &[(a_addr, &[0]), (cur_addr, &cur0), (tok_addrs[p], &tok0_arr)],
        )?;
        let first_want = force_k.unwrap_or(kmax as u64);
        let first_k = {
            let rt = eng.specdec.as_ref().unwrap();
            rt.layer_skip
                .as_ref()
                .unwrap()
                .cap_next_k(eng.max_ctx.saturating_sub(cursor), 0, first_want)
        };
        let first_nch = chunks_for(cursor + first_k, max_chunks);
        {
            let Qwen3Engine {
                specdec,
                spec,
                dev,
                cache,
                driver_version,
                weights_addr,
                kv_addr,
                gdn_state,
                ..
            } = eng;
            let rt = specdec.as_mut().unwrap();
            let ls = rt.layer_skip.as_mut().unwrap();
            ls.ensure_chunk(
                spec,
                sampled,
                first_nch,
                &rt.elf_hashes,
                &rt.samp_elf_hashes,
                dev,
                cache,
                driver_version,
                weights_addr,
                kv_addr,
                gdn_state,
                &rt.addr,
            )?;
            ls.enqueue_draft(dev, sampled, p, first_k, first_nch)?;
        }
        ls_avail = first_k;
        first_ids = vec![first_tok; blk];
    } else {
        let mut first_writes: Vec<(u64, &[i32])> = vec![(a_addr, a0), (cur_addr, &cur0)];
        if df2_fusion.is_some() {
            if let Some(k0) = df2_first_k {
                let write_len = dfusion_wave::write_len(k0, blk)?;
                first_writes.push((ids_addr, &first_ids[..write_len]));
            }
        } else {
            first_writes.push((ids_addr, &first_ids));
        }
        if let Some(a) = cur0_addr {
            first_writes.push((a, &cur0));
        }
        write_i32s(eng, &first_writes)?;
        drop(first_writes);
    }
    let mut cur_ids = first_ids;

    // A device drafter keeps every step input on the card, so the next step is enqueued while
    // the current one runs (two launches in flight, the host's enqueue and read-back hidden under
    // device time). A host drafter needs each result before it can write the next ids.
    // The sample check reads each step's logits back before the next step overwrites them.
    // A drafter calibration run reads the block's site buffers after every step.
    let calibrating = eng
        .specdec
        .as_ref()
        .and_then(|rt| rt.drafter.as_ref())
        .is_some_and(|d| d.calibrating());
    // [gate] `gate_fresh`: a gated step is launched after the step before it completed, so the
    // host reads that step's valid rows before it picks the width. The lookup check reads every
    // step's rows back before the next step overwrites what they were made from.
    let (gate_fresh, lookup_check) = eng
        .specdec
        .as_ref()
        .and_then(|rt| rt.drafter.as_ref())
        .map_or((false, false), |d| (d.cfg.gate_fresh && !sampled, d.cfg.lookup_check));
    // TODO(rusty-bends-overhaul): host proposals may be uploaded only after
    // their predecessor has drained and its accepted prefix is known.
    let depth = dfusion_wave::queue_depth(
        fusion.is_some() || df2_fusion.as_ref().is_some_and(|d| d.active()),
        oracle.is_some() || check || calibrating || gate_fresh || lookup_check || host_picks,
    );
    let mut lookup_stat = LookupCheckStat::default();
    let emit_addr = {
        let rt = eng.specdec.as_ref().unwrap();
        [rt.addr["sp_emit0"], rt.addr["sp_emit1"]]
    };
    // [ghost] each step's block of ids (row 0 its anchor, then its drafts), read back for a
    // request that asks for ghost drafts once the step that wrote it has completed
    let ghost = params.ghost.clone();
    let ids_addrs = {
        let rt = eng.specdec.as_ref().unwrap();
        [rt.addr["sp_ids0"], rt.addr["sp_ids1"]]
    };
    let mut events = if depth > 1 {
        let mk = || {
            eng.dev
                .create_event(false)
                .map_err(|e| format!("create step event: {e}"))
        };
        Some([mk()?, mk()?])
    } else {
        None
    };
    struct Flight {
        k: u64,
        p: usize,
        /// 0-based speculative step index of this launch.
        step: u64,
        /// Capture-only DFlash2 DFusion: true while this step's `sp_ids{p}` is still being
        /// written by its predecessor and must be observed after that predecessor completes.
        df2_pending: bool,
        /// [taps] the launch's number and the tap buffers it writes
        tl: ins_rt::Launch,
        launched: Instant,
        /// [gate] the kind of report its width was chosen under
        class: Option<usize>,
        /// [branch] the lookup branch's threshold on the card when it was launched
        bmin: u64,
    }
    // [gate] valid rows of the step to collect next (each step's walk decides the next one's),
    // and per valid-row count: launches, their time, the drafts they accepted
    let (gate_by_rows, kblk) = eng
        .specdec
        .as_ref()
        .and_then(|rt| rt.drafter.as_ref())
        .map_or((false, 0), |d| (gate_on && d.cfg.gate_width, d.cfg.block - 1));
    // [lookup] the steps keep the request's token history (they have lookup rows): their tail
    // writes one history element past the step's last row
    let keeps_history = eng.specdec.as_ref().is_some_and(|rt| rt.keeps_history());
    let mut host_lookup = (keeps_history
        && eng.specdec.as_ref().is_some_and(|rt| rt.drafter.is_none()))
    .then(|| {
        let mut h = lookup::HostLookup::new(&eng.specdec.as_ref().unwrap().history);
        h.push(first_tok);
        h
    });
    // (with reports to choose from, a wide step is not launched just to be timed)
    policy.lazy_wide = gate_by_rows || host_lookup.is_some();
    let mut gate_rows: u64 = dspine::GATE_ALL_ROWS as u64;
    // the last report read (it describes the rows of the step collected next; the width chosen
    // from it is the step's after that)
    let mut report: Option<GateReport> = None;
    // [branch] the lookup branch's match threshold: reset on the card for this request, then
    // moved as its rows are accepted or not
    let branch_cfg = eng.specdec.as_ref().and_then(|rt| {
        let d = rt.drafter.as_ref()?;
        let (pskip, smin) = d.cfg.gate?;
        let on = gate_on
            && d.cfg.lookup > 0
            && d.cfg.lookup_branch != crate::verified::LookupMode::LookTail;
        let addr = rt.addr.get(dspine::GATE_CFG).copied()?;
        on.then(|| (d.cfg.clone(), pskip, smin, addr))
    });
    let mut branch = branch_cfg
        .as_ref()
        .map(|(dc, ..)| BranchThreshold::new(dc.lookup_branch_min, dc.lookup_branch_low, dc.lookup_branch));
    let write_branch = |eng: &mut Qwen3Engine, bmin: u64| -> Result<(), String> {
        let Some((dc, pskip, smin, addr)) = &branch_cfg else {
            return Ok(());
        };
        let words: Vec<i32> = dc
            .gate_cfg_words(*pskip, *smin, bmin)
            .iter()
            .map(|v| v.to_bits() as i32)
            .collect();
        write_i32s(eng, &[(*addr, &words)])
    };
    if let Some(b) = &branch {
        write_branch(eng, b.now)?;
    }
    let mut gate_stat: BTreeMap<u64, (u64, f64, u64)> = BTreeMap::new();
    let gate_addr = {
        let rt = eng.specdec.as_ref().unwrap();
        [rt.addr["sp_a0"], rt.addr["sp_a1"]]
    };
    let mut flights: std::collections::VecDeque<Flight> = std::collections::VecDeque::new();
    let mut next_step: u64 = 0;
    let mut last_done = Instant::now();
    // [step] completion-interval sums per verify width (verbose report)
    let mut width_ms: BTreeMap<u64, (f64, u64)> = BTreeMap::new();
    // From here on a launch may be queued: every error or unwind drains the device first.
    fn drain_or_preserve_spec(
        eng: &mut Qwen3Engine,
        events: &mut Option<[crate::synapse::device::DeviceEvent; 2]>,
    ) -> Result<(), crate::synapse::ffi::SynapseError> {
        let res = eng.dev.sync_all();
        if res.is_err() || eng.dev.is_undrained() {
            eng.preserve_resources_for_teardown();
            if let Some(evs) = events.as_mut() {
                for ev in evs {
                    ev.leak_for_device_teardown();
                }
            }
        }
        res
    }
    let defer = std::env::var("GAUDIUM_SPEC_DEFER").as_deref() == Ok("1");
    let loop_res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| -> Result<(), String> {
        macro_rules! tryd {
            ($e:expr) => {
                match $e {
                    Ok(v) => v,
                    Err(e) => {
                        if let Err(se) = drain_or_preserve_spec(eng, &mut events) {
                            return Err(format!("{e}; stream drain failed ({se})"));
                        }
                        return Err(e);
                    }
                }
            };
        }
        loop {
        // ---- enqueue ----
        while flights.len() < depth
            && crate::verified::spec_submit_ready(defer, !flights.is_empty())
        {
            if stopped_by_cancel || is_cancelled() {
                stopped_by_cancel = true;
                break;
            }
            // Do not enqueue ahead of a step that may already complete the request's budget:
            // the extra launch would run for nothing and hold the card after the last token.
            if budget.remaining() <= flights.iter().map(|f| f.k + 1).sum::<u64>() {
                break;
            }
            // the cursor of the step to launch lies in [cur_lo, cur_hi] until the flights land
            let cur_lo = cursor + flights.len() as u64;
            let cur_hi = cursor + flights.iter().map(|f| f.k + 1).sum::<u64>();
            // the rows a step may have from that cursor on: the context's positions left, less
            // the one the history's last token takes when the steps keep a history
            // (`ds_step_room`)
            let room = crate::verified::ds_step_room(
                eng.max_ctx.saturating_sub(cur_hi),
                keeps_history,
            );
            if room == 0 {
                break;
            }
            // [step] a device-trace window opens / closes on a drained stream only
            if !tryd!(prof_rt::before_launch(
                eng,
                stats.launches + flights.len() as u64,
                flights.len()
            )) {
                break;
            }
            // [area] the widths whose rows x chunks the plan holds buffers for at this cursor
            let in_area = |k: u64| {
                let nch = chunks_for(cur_hi + k + 1, max_chunks);
                crate::verified::ds_step_in_area(k + 1, nch, row_area)
            };
            // [gate] the kind of the last report selects the acceptance record the policy uses
            // [lookup] without a gate, the host's own search of the tokens read back is the signal
            let class = if force_k.is_some() || ks.len() <= 1 {
                None
            } else if let Some(h) = &host_lookup {
                Some(if h.matches() { CLASS_LOOKUP_TAIL } else { CLASS_WHOLE_BLOCK })
            } else if gate_by_rows {
                report.map(|r| signal_class(&r, kblk))
            } else {
                None
            };
            let want = match force_k {
                Some(fk) if fk < room && in_area(fk) => fk,
                Some(_) => 0,
                None if ks.len() > 1 => {
                    let pending: Vec<u64> = flights.iter().map(|f| f.k).collect();
                    policy.choose(class, room, &pending, &in_area)
                }
                None if ks[0] < room && in_area(ks[0]) => ks[0],
                None => 0,
            };
            // `tk` = the step recipe's key: its rows, or an MTP step's rows and draft count
            let (k, tk, drafts_next) = if is_ls {
                let k = ls_avail.min(want);
                let kd = eng
                    .specdec
                    .as_ref()
                    .unwrap()
                    .layer_skip
                    .as_ref()
                    .unwrap()
                    .cap_next_k(room, k + 1, want);
                (k, k + 1, kd)
            } else if is_mtp {
                // verify at most the chosen width of the drafted block (a narrower choice takes
                // effect at once, a wider one a step later); `want == 0` near the end of the
                // context is the 1-row fallback, which drafts nothing
                let k = mtp_avail.min(want);
                let kd = mtp_next_drafts(&ks, k, want);
                (k, mtp_step_key(k + 1, kd), kd)
            } else if keeps_history {
                // (a drafter whose one-row step writes neither drafts nor history leaves none to
                // verify, and stays at one row: the gap in the history is never filled)
                let k = mtp_avail.min(want);
                (k, k + 1, crate::verified::ds_chain_left(k, kmax as u64, one_row_tail))
            } else {
                (want, want + 1, want)
            };
            let t = k + 1;
            let chunks = |cur: u64| chunks_for(cur + t, max_chunks);
            let nch = chunks(cur_hi);
            if chunks(cur_lo) != nch {
                // the chunk count this step needs depends on a result still in flight
                break;
            }
            tryd!(ensure_step_as(eng, sampled, tk, nch));
            let ls_nch_d = if is_ls {
                let nch_d = chunks_for(cur_hi + t + drafts_next, max_chunks);
                let Qwen3Engine {
                    specdec,
                    spec,
                    dev,
                    cache,
                    driver_version,
                    weights_addr,
                    kv_addr,
                    gdn_state,
                    ..
                } = eng;
                let rt = specdec.as_mut().unwrap();
                let ls = rt.layer_skip.as_mut().unwrap();
                tryd!(ls.ensure_chunk(
                    spec,
                    sampled,
                    nch_d,
                    &rt.elf_hashes,
                    &rt.samp_elf_hashes,
                    dev,
                    cache,
                    driver_version,
                    weights_addr,
                    kv_addr,
                    gdn_state,
                    &rt.addr,
                ));
                nch_d
            } else {
                0
            };
            let step = next_step;
            let df2_pending = if let Some(df2_f) = &df2_fusion {
                if step == 0 {
                    if df2_first_k != Some(k) {
                        tryd!(Err::<(), String>(format!(
                            "DFusion DFlash2: step 0 verify width changed ({df2_first_k:?} vs {k})"
                        )));
                    }
                    false
                } else if flights.is_empty() {
                    // Predecessor step has already drained (depth == 1 active, or depth == 2 after
                    // a pipeline stall), so sp_ids{p} is complete and safe to read (and rewrite if
                    // active and changed) before launching this step.
                    let expected_anchor = tryd!(generated
                        .last()
                        .copied()
                        .ok_or_else(|| "DFusion DFlash2: missing last emitted token".to_string()));
                    tryd!(dfusion_wave::handoff(
                        eng,
                        df2_f,
                        ids_addrs[p],
                        k,
                        blk,
                        expected_anchor,
                        step,
                        df2_f.active(),
                    ));
                    false
                } else {
                    if df2_f.active() {
                        tryd!(Err::<(), String>(
                            "DFusion DFlash2: active tap cannot enqueue ahead while a step is in flight"
                                .to_string()
                        ));
                    }
                    // Capture-only pipelined step: its producer is still writing sp_ids{p}.
                    true
                }
            } else {
                false
            };
            let t_launch = Instant::now();
            // [taps] counted before it is submitted; with two launches in flight the second
            // pair of four writes the tapped tensors' other two buffers
            let tl = ins_rt::launch(eng, depth > 1, p);
            {
                let rt = eng.specdec.as_ref().unwrap();
                let step = if sampled {
                    &rt.ssteps[&(tk, nch)]
                } else {
                    &rt.steps[&(tk, nch)]
                };
                let prepared = match &step.launches_b {
                    Some(b) if tl.second => &b[p],
                    _ => &step.launches[p],
                };
                // No host launch marks here: with two launches in flight a mark would be paired
                // with the `live.step` of the older launch. The reporter times these steps by
                // their token arrivals and takes their bytes from the armed launch model
                // (`spec::readout::arm`), which a pending mark would switch off.
                tryd!(step
                    .recipe
                    .launch_prepared(&eng.dev, prepared)
                    .map_err(|e| format!("launch spec step (cursor<={cur_hi}, T={t}): {e}")));
                if let Some(ls) = rt.layer_skip.as_ref() {
                    tryd!(ls.enqueue_draft(&eng.dev, sampled, p ^ 1, drafts_next, ls_nch_d));
                }
            }
            if lp_rt::wanted(params) && !host_picks {
                // the launch's verify rows, before the next launch overwrites them (a host-picked
                // request's entries come from the rows its picks read)
                tryd!(lp_rt::enqueue_rows(eng, addr_logits, logits_bytes, t, p));
            }
            if let Some(ev) = &events {
                tryd!(ev[p]
                    .record_compute(&eng.dev)
                    .map_err(|e| format!("record step event: {e}")));
            }
            stats.host_ms[0] += t_launch.elapsed().as_secs_f64() * 1000.0;
            if let Some(b) = branch.as_mut() {
                b.at_low += u64::from(b.now < b.strict);
            }
            if let (Some(tap), true) = (&ghost, flights.is_empty()) {
                // [ghost] no older step is in flight: this step's block was written by a step
                // that completed (or by the host), and only this launch reads it now
                let cap = accept_cap(gate_on, gate_rows, k);
                tryd!(ghost_out(eng, tap, ids_addrs[p], k, cap, budget.remaining(), blk, false));
            }
            flights.push_back(Flight {
                k,
                p,
                step,
                df2_pending,
                tl,
                launched: t_launch,
                class,
                bmin: branch.as_ref().map_or(0, |b| b.now),
            });
            next_step += 1;
            mtp_avail = drafts_next; // what the step just enqueued leaves for the next one
            ls_avail = drafts_next;
            p ^= 1;
        }
        let Some(f) = flights.pop_front() else {
            break;
        };
        if stopped_by_cancel {
            flights.push_front(f);
            break;
        }

        // ---- collect the oldest step ----
        let (k, t) = (f.k, f.k + 1);
        let t_wait = Instant::now();
        match &events {
            Some(ev) => tryd!(ev[f.p]
                .synchronize()
                .map_err(|e| format!("wait spec step (cursor={cursor}): {e}"))),
            None => tryd!(unsafe { eng.dev.sync_stream(eng.dev.compute_stream()) }
                .map_err(|e| format!("sync spec step (cursor={cursor}): {e}"))),
        }
        stats.host_ms[1] += t_wait.elapsed().as_secs_f64() * 1000.0;
        let t_read = Instant::now();
        let emitted = tryd!(read_i32s(eng, emit_addr[f.p], t as usize));
        let n_emit = emitted.iter().take_while(|&&v| v >= 0).count();
        if n_emit == 0 {
            let drain_note = drain_or_preserve_spec(eng, &mut events)
                .err()
                .map_or(String::new(), |se| format!("; stream drain failed ({se})"));
            return Err(format!(
                "spec step at cursor {cursor}: the accept kernel emitted no token ({emitted:?}){drain_note}"
            ));
        }
        let a = n_emit - 1;
        if oracle.is_some() {
            // test mode: the device accept must equal the host twin on the verify argmaxes
            let tokens = tryd!(read_i32s(eng, addr_tokens, t as usize));
            let want = chain_accept(&cur_ids[..t as usize], &tokens);
            if want != a || emitted[a] != tokens[a] || emitted[..a] != cur_ids[1..=a] {
                let drain_note = drain_or_preserve_spec(eng, &mut events)
                    .err()
                    .map_or(String::new(), |se| format!("; stream drain failed ({se})"));
                return Err(format!(
                    "spec step at cursor {cursor}: device accept {a} / emitted {emitted:?} disagrees with the host twin {want} (ids {:?}, tokens {tokens:?}){drain_note}",
                    &cur_ids[..t as usize]
                ));
            }
        }
        if check {
            // debug: every verify row of this step against the host twin, on the card's logits
            // (row `i` at `cursor` samples sequence index `cursor + i + 1`), then the next
            // block's coupled walk (anchored on the bonus token at `cursor + n_emit`)
            let tok_read_addr = if is_ls { tok_addrs[f.p ^ 1] } else { addr_tokens };
            let tokens = tryd!(read_i32s(eng, tok_read_addr, t as usize));
            let row_bytes = eng.spec.vocab * 2;
            for (i, &tok) in tokens.iter().enumerate() {
                tryd!(samp_rt::check_row(
                    eng,
                    addr_logits + i as u64 * row_bytes,
                    (cursor + i as u64 + 1) as u32,
                    tok
                ));
            }
            if t > 1 {
                tryd!(check_coupled_walk(eng, (cursor + n_emit as u64) as u32));
            }
        }
        if calibrating && t > 1 {
            tryd!(calibrate_drafter(eng));
        }
        // [host picks] the host's tokens replace the card's: the rows the step computed are read
        // back in order and picked with the shared per-position pick, and where the tokens differ
        // the inputs the card left for the next step are corrected (one step in flight: nothing
        // has read them yet)
        let mut host_lps: Option<Vec<crate::logprobs::TokenLogprob>> = None;
        let (emitted, n_emit, a) = if let Some(reader) = reader.as_mut() {
            let cap = accept_cap(gate_on, gate_rows, k);
            let rows = (cap + 1).min(t).min(budget.remaining().max(1)) as usize;
            let ids = tryd!(read_i32s(eng, ids_addrs[f.p], rows));
            let index0 = generated.len();
            let mut lps = Vec::new();
            let host = tryd!(host_chain_emit(
                &ids,
                |tok| params.stop_on_eos && is_eos(tok),
                |i| {
                    let (tok, lp) = host_pick_row(eng, reader, addr_logits, cursor, i, index0)?;
                    lps.extend(lp);
                    Ok(tok)
                }
            ));
            if let Some(fix) = tryd!(host_fix(&emitted[..n_emit], &host, cursor, t)) {
                let bufs = FixBufs::single(eng.specdec.as_ref().expect("spec runtime"), f.p ^ 1);
                tryd!(write_host_fix(eng, bufs, fix, cursor, &host));
            }
            host_lps = Some(lps);
            let n = host.len();
            let mut em = host;
            em.push(-1);
            (em, n, n - 1)
        } else {
            (emitted, n_emit, a)
        };
        stats.host_ms[2] += t_read.elapsed().as_secs_f64() * 1000.0;
        // steady state: one step per completion interval; the first step counts from its launch
        let now = Instant::now();
        let step_ms = now.duration_since(last_done.max(f.launched)).as_secs_f64() * 1000.0;
        last_done = now;

        stats.launches += 1;
        stats.accept_hist[a] += 1;
        // [gate] this step verified only its valid rows; its walk wrote the next step's. The
        // drafts it may have accepted are bounded by the verified core (`ds_accept_cap`): a
        // draft from a row that was not computed would not be the target's token.
        let cap = accept_cap(gate_on, gate_rows, k);
        if a as u64 > cap {
            let drain_note = drain_or_preserve_spec(eng, &mut events)
                .err()
                .map_or(String::new(), |se| format!("; stream drain failed ({se})"));
            return Err(format!(
                "spec step at cursor {cursor}: the card accepted {a} drafts in a step of {t} rows with {gate_rows} valid rows (at most {cap}){drain_note}"
            ));
        }
        let valid = cap + 1;
        // [branch] this step's rows were described by the report read one step ago
        if let (Some(b), Some(rows)) = (branch.as_mut(), report.as_ref()) {
            if let Some(bmin) = b.observe(rows, kblk, k, a) {
                tryd!(write_branch(eng, bmin));
            }
        }
        if gate_on {
            let next = tryd!(read_i32s(eng, gate_addr[f.p ^ 1], dspine::GATE_WORDS as usize));
            gate_rows = (next[1].max(1)) as u64;
            report = Some(GateReport {
                valid: gate_rows,
                trusted: next[2].max(1) as u64,
                lookup: next[3].max(0) as u64,
            });
        }
        for i in 0..cap as usize {
            stats.verified[i] += 1;
        }
        *stats.widths.entry(k).or_insert(0) += 1;
        policy.observe(f.class, k, a, step_ms);
        // the first launches of a request start on an idle card and are not steady-state steps
        if stats.launches > 2 {
            let e = width_ms.entry(k).or_insert((0.0, 0));
            e.0 += step_ms;
            e.1 += 1;
            if gate_on {
                let g = gate_stat.entry(valid).or_insert((0, 0.0, 0));
                g.0 += 1;
                g.1 += step_ms;
                g.2 += a as u64;
            }
        }

        // row `i` of the verify gave emitted token `i` (the accepted drafts, then the bonus)
        let lps = match host_lps.take() {
            Some(v) => v,
            None => tryd!(lp_rt::slot_entries(eng, f.p, t, &emitted[..n_emit], params)),
        };
        // step taps: row 0 read the last token emitted before this step, row i the draft it
        // accepted as emitted token i - 1
        // (reported once the loop below has handed the tokens over)
        let mut toks_in = vec![*generated.last().unwrap_or(&first_tok)];
        toks_in.extend_from_slice(&emitted[..a]);
        let top1: Vec<f32> = lps.iter().map(|e| e.logprob as f32).collect();
        let mut lps = lps.into_iter();
        let mut step_emitted = 0u64;
        for &tok in &emitted[..n_emit] {
            if budget.remaining() == 0 {
                break;
            }
            budget.record_emitted(1);
            generated.push(tok);
            if let Some(h) = host_lookup.as_mut() {
                h.push(tok);
            }
            step_emitted += 1;
            lp_rt::push(params, lps.next());
            on_token(tok);
            if params.stop_on_eos && is_eos(tok) {
                stopped_by_eos = true;
                break;
            }
        }
        // step taps: only the rows whose tokens the loop handed over (the budget, an end-of-text
        // token or the circuit breaker can end the reply inside this step; `t` stays the step's
        // row count: the stride of its buffers). A chain's accepted rows are its first rows, and
        // every one holds final keys.
        {
            let n_out = step_emitted as usize;
            let rows = ins_rt::first_rows(n_out);
            tryd!(ins_rt::step(eng, ins_rt::Path::Verify, f.tl, t, &rows, cursor, n_out as u64, &toks_in, &emitted[..n_out], &top1));
        }
        stats.emitted += step_emitted;
        if let (Some(tap), Some(next), false) =
            (&ghost, flights.front(), stopped_by_eos || budget.remaining() == 0)
        {
            // [ghost] the step in flight reads the block this step's walk wrote (complete now);
            // its drafts go out with this step's report, which follows
            let (nk, np) = (next.k, next.p);
            let cap = accept_cap(gate_on, gate_rows, nk);
            tryd!(ghost_out(eng, tap, ids_addrs[np], nk, cap, budget.remaining(), blk, true));
        }
        // A circuit breaker may have suppressed part of this block inside
        // on_token. The request will fail at settle(). Discard this block
        // before publishing supervision, and let normal teardown drain ahead.
        if params.dfusion.is_some() && eng.breaker.as_ref().is_some_and(|b| b.ended()) {
            stopped_by_cancel = true;
            break;
        }
        if let Some(tap) = fusion {
            tap.seed_progress(generated, k as usize, a);
        }
        if let Some(df2_f) = &df2_fusion {
            if f.df2_pending {
                tryd!(Err::<(), String>(format!(
                    "DFusion DFlash2: step {} completed without observing its proposal block",
                    f.step
                )));
            }
            let delivered = &emitted[..step_emitted as usize];
            tryd!(df2_f.commit(delivered, k as usize, a));
        }
        eng.live.step(step_emitted, k, a as u64);
        if stopped_by_eos || budget.remaining() == 0 {
            break;
        }
        if let Some(df2_f) = &df2_fusion {
            let remaining_flights = flights.len();
            if remaining_flights > 0 {
                let (nk, np, nstep, need_observe) = {
                    let next = flights.front().expect("non-empty flights");
                    let need = tryd!(dfusion_wave::check_pipelined_next(
                        df2_f.active(),
                        remaining_flights,
                        f.step,
                        f.p,
                        next.step,
                        next.p,
                        next.df2_pending,
                    ));
                    (next.k, next.p, next.step, need)
                };
                if need_observe {
                    if is_cancelled() {
                        stopped_by_cancel = true;
                        break;
                    }
                    flights.front_mut().expect("non-empty flights").df2_pending = false;
                    let expected_anchor = tryd!(generated
                        .last()
                        .copied()
                        .ok_or_else(|| "DFusion DFlash2: missing last emitted token".to_string()));
                    // Producer `f` has synchronized and committed, `next` only reads `sp_ids{np}`,
                    // and the step that would overwrite `sp_ids{np}` has not been enqueued yet.
                    tryd!(dfusion_wave::handoff(
                        eng,
                        df2_f,
                        ids_addrs[np],
                        nk,
                        blk,
                        expected_anchor,
                        nstep,
                        false,
                    ));
                }
            }
        }

        cursor += n_emit as u64;
        if lookup_check {
            // debug: the lookup rows and valid rows this step left for the next one, against the
            // host twin on the request's own tokens
            tryd!(check_lookup_rows(
                eng,
                f.p ^ 1,
                &generated[n0 - 1..],
                gate_on,
                f.bmin,
                &mut lookup_stat
            ));
        }
        if let Some(tap) = fusion {
            cur_ids = tryd!(tap.seed_chain(generated, blk));
            let ids_addr = eng.specdec.as_ref().unwrap().addr[&format!("sp_ids{p}")];
            tryd!(write_i32s(eng, &[(ids_addr, &cur_ids)]));
        } else if let Some(o) = &oracle {
            // the next step's row 0 is the bonus token; its drafts are the known continuation
            cur_ids = oracle_ids(o, generated);
            let ids_addr = eng.specdec.as_ref().unwrap().addr[&format!("sp_ids{p}")];
            tryd!(write_i32s(eng, &[(ids_addr, &cur_ids)]));
        }
        }
        Ok(())
    }));
    match loop_res {
        Ok(Ok(())) => {}
        Ok(Err(e)) => return Err(e),
        Err(panic) => {
            let _ = drain_or_preserve_spec(eng, &mut events);
            std::panic::resume_unwind(panic);
        }
    }
    // Decode time ends with the last token; a step enqueued ahead of an EOS / cancel still runs
    // on the card: wait for it and drop its tokens.
    let decode_ms = t_decode.elapsed().as_secs_f64() * 1000.0;
    if !flights.is_empty() {
        let t_drain = Instant::now();
        let sync_res = unsafe { eng.dev.sync_stream(eng.dev.compute_stream()) };
        if sync_res.is_err() || eng.dev.is_undrained() {
            eng.preserve_resources_for_teardown();
            if let Some(evs) = events.as_mut() {
                for ev in evs {
                    ev.leak_for_device_teardown();
                }
            }
            return Err(match sync_res {
                Err(e) => format!("drain spec steps: {e}"),
                Ok(()) => "drain spec steps: device drainage unconfirmed".into(),
            });
        }
        stats.drain_ms = t_drain.elapsed().as_secs_f64() * 1000.0;
    }
    prof_rt::end_request(eng, stats.launches + flights.len() as u64)?;
    if calibrating {
        let rt = eng.specdec.as_ref().unwrap();
        if let Some(d) = rt.drafter.as_ref() {
            d.calibrate_store(rt.verbose)?;
        }
    }

    let decode_tokens = generated.len() - n0;
    if eng.specdec.as_ref().unwrap().verbose && stats.launches > 0 {
        let n = stats.launches as f64;
        eprintln!(
            "[gaudium] spec host split per launch: enqueue {:.3} ms, wait {:.3} ms, read-back {:.3} ms; widths K:launches {:?}; drained after the last token: {:.1} ms",
            stats.host_ms[0] / n,
            stats.host_ms[1] / n,
            stats.host_ms[2] / n,
            stats.widths,
            stats.drain_ms
        );
        let per: Vec<String> = width_ms
            .iter()
            .map(|(k, (ms, c))| format!("K={k}: {:.3} ms x{c}", ms / *c as f64))
            .collect();
        eprintln!(
            "[gaudium] spec step time by verify width (completion interval, first 2 launches excluded): {}",
            per.join(", ")
        );
        if gate_on {
            let per: Vec<String> = gate_stat
                .iter()
                .map(|(v, (n, ms, acc))| {
                    format!("{v}: x{n} {:.2} ms a={:.2}", ms / *n as f64, *acc as f64 / *n as f64)
                })
                .collect();
            let (n, rows): (u64, u64) = gate_stat
                .iter()
                .fold((0, 0), |(n, r), (v, g)| (n + g.0, r + v * g.0));
            eprintln!(
                "[gaudium] spec gate: mean valid rows {:.2} | by valid rows (launches, ms/launch, accepted drafts/launch): {}",
                rows as f64 / n.max(1) as f64,
                per.join(", ")
            );
            let per: Vec<String> = policy
                .seen
                .iter()
                .enumerate()
                .filter(|(_, e)| e.0 > 0)
                .map(|(c, e)| {
                    format!(
                        "{c}: x{} K={:.1} a={:.2}",
                        e.0,
                        e.1 as f64 / e.0 as f64,
                        e.2 as f64 / e.0 as f64
                    )
                })
                .collect();
            if let Some(b) = &branch {
                eprintln!(
                    "[gaudium] spec lookup branch: match threshold {} / {}: {} of {} launches under {}, {} changes",
                    b.strict, b.low, b.at_low, stats.launches, b.low, b.changes
                );
            }
            eprintln!(
                "[gaudium] spec width by report (kind: launches, drafts verified/launch, accepted/launch; kinds 0-3 = the walk trusts up to 1 / 3 / 7 / more drafts, 4 = its whole block, 5 = lookup rows at a cut chain, 6 = lookup rows after the block): {}",
                per.join(", ")
            );
        }
    }
    if lookup_check && eng.specdec.as_ref().unwrap().verbose {
        eprintln!(
            "[gaudium] spec lookup check: {} steps equal to the host twin | lookup rows laid out in {} | match tokens (steps): {}",
            lookup_stat.steps,
            lookup_stat.used,
            lookup_stat
                .by_n
                .iter()
                .map(|(n, c)| format!("{n}: x{c}"))
                .collect::<Vec<_>>()
                .join(", ")
        );
    }
    eng.specdec.as_mut().unwrap().last_stats = stats.clone();
    eng.specdec.as_mut().unwrap().width_cost[usize::from(sampled)] = policy.into_cost();
    Ok(SpecDecodeOut {
        decode_ms,
        decode_tokens,
        stopped_by_eos,
        stopped_by_cancel,
        stats,
    })
}

/// Drafter calibration run: reads the GEMM input sites of the block the last launch drafted.
fn calibrate_drafter(eng: &mut Qwen3Engine) -> Result<(), String> {
    let Qwen3Engine { specdec, dev, .. } = eng;
    let Some(rt) = specdec.as_mut() else {
        return Ok(());
    };
    let SpecRuntime { drafter, addr, .. } = rt;
    match drafter.as_mut() {
        Some(d) if d.calibrating() => d.calibrate_observe(dev, addr),
        _ => Ok(()),
    }
}

/// `sample_check` of a coupled DSpine block: walks the block again on the host from the card's
/// own scores, candidates and row scales (the CPU twin of `gaudium_ds_cwalk`) and compares the
/// drafts. `base` = the block anchor's sequence index. No-op for other drafters.
/// What the lookup check saw over a request.
#[derive(Debug, Default)]
struct LookupCheckStat {
    steps: u64,
    used: u64,
    by_n: BTreeMap<u64, u64>,
}

/// Debug (`--draft-lookup-check`): the ids and valid rows a step left for the next one (step
/// parity `q`) against [`dspine::lookup_twin`] on the request's tokens. `gen` = the generated
/// tokens from the first one (the first step's root) to the next step's root.
fn check_lookup_rows(
    eng: &mut Qwen3Engine,
    q: usize,
    gen: &[i32],
    gated: bool,
    branch_min: u64,
    stat: &mut LookupCheckStat,
) -> Result<(), String> {
    let (dc, ids_addr, a_addr, chain_addr, walk_addr, mut seq) = {
        let rt = eng.specdec.as_ref().expect("spec runtime");
        let d = rt.drafter.as_ref().expect("the lookup rows are a DSpine drafter's");
        let chain = rt
            .addr
            .get("next_chain")
            .copied()
            .ok_or("lookup check: the step has no next_chain tensor")?;
        (
            d.cfg.clone(),
            rt.addr[&format!("sp_ids{q}")],
            rt.addr[&format!("sp_a{q}")],
            chain,
            rt.addr.get(dspine::GATE_WALK).copied(),
            rt.history.clone(),
        )
    };
    seq.extend_from_slice(gen);
    let w = dc.step_ids() as usize;
    let chain = read_i32s(eng, chain_addr, dc.block as usize)?;
    let got = read_i32s(eng, ids_addr, w)?;
    let (vw, cf, got_valid) = match (gated, walk_addr) {
        (true, Some(wa)) => {
            let walk = read_i32s(eng, wa, dspine::GATE_WORDS as usize)?;
            let next = read_i32s(eng, a_addr, dspine::GATE_WORDS as usize)?;
            if next[2] != walk[2] {
                return Err(format!(
                    "lookup check at token {}: the tail handed on {} trusted rows, the walk wrote {}",
                    seq.len() + gen.len(),
                    next[2],
                    walk[2]
                ));
            }
            (walk[1].max(0) as u64, walk[2].max(0) as u64, Some((next[1], next[3])))
        }
        (true, None) => return Err("lookup check: the gated step has no walk tensor".into()),
        (false, _) => (dc.block, dc.block, None),
    };
    if seq.last() != chain.first() {
        return Err(format!(
            "lookup check at token {}: the block's root {:?} is not the last verified token {:?}",
            seq.len(),
            chain.first(),
            seq.last()
        ));
    }
    let mode = if gated {
        dc.lookup_branch
    } else {
        crate::verified::LookupMode::LookTail
    };
    let want = dspine::lookup_twin(
        &seq,
        &chain,
        vw,
        cf,
        w,
        mode,
        dc.lookup_cap(),
        dc.lookup_nmin(gated),
        // (the threshold on the card when the step that laid these rows out was launched)
        if branch_min > 0 { branch_min } else { dc.lookup_branch_min },
        dc.lookup_branch_rows,
    );
    let want_laid = if want.used {
        want.valid.saturating_sub(1 + crate::verified::ds_lookup_cut(mode, dc.block - 1, cf))
    } else {
        0
    };
    if want.ids != got
        || got_valid.is_some_and(|(v, g)| v as i64 != want.valid as i64 || g as i64 != want_laid as i64)
    {
        // what the scan's members reported, and where the card's two history buffers differ
        // from the request's tokens (the one this step wrote holds all of them, the one it read
        // everything but the last steps' tokens; before the second step one of them is unwritten)
        let mut seen = String::new();
        let (part_addr, hist_addrs) = {
            let rt = eng.specdec.as_ref().expect("spec runtime");
            (
                rt.addr.get("pl_part").copied(),
                [rt.addr.get("sp_hist0").copied(), rt.addr.get("sp_hist1").copied()],
            )
        };
        if let Some(pa) = part_addr {
            let part = read_i32s(eng, pa, 48)?;
            let best: Vec<(i32, i32)> = part.chunks(2).map(|c| (c[0], c[1])).collect();
            seen += &format!("; scan members (tokens, end): {best:?}");
        }
        let settled = seq.len().saturating_sub(80);
        let per = (eng.stage_io.as_slice().len() / 4).max(1);
        for (b, addr) in hist_addrs.iter().enumerate() {
            let Some(addr) = *addr else { continue };
            let (mut bad, mut first, mut last) = (0usize, None, 0usize);
            let mut at = 0usize;
            while at < settled {
                let n = per.min(settled - at);
                let got = read_i32s(eng, addr + (at * 4) as u64, n)?;
                for (i, (g, w)) in got.iter().zip(&seq[at..at + n]).enumerate() {
                    if g != w {
                        bad += 1;
                        first.get_or_insert(at + i);
                        last = at + i;
                    }
                }
                at += n;
            }
            seen += &format!(
                "; history buffer {b}: {bad} of its first {settled} positions differ from the request's tokens{}",
                first.map_or(String::new(), |f| format!(" (first {f}, last {last})"))
            );
        }
        return Err(format!(
            "lookup check at token {}: the card laid out {got:?} (valid rows, lookup rows {got_valid:?}), the host twin {:?} (valid rows {}, lookup rows {want_laid}; match of {} tokens ending at {}, walk rows {vw}, trusted {cf}, chain {chain:?}){seen}",
            seq.len(),
            want.ids,
            want.valid,
            want.n,
            want.p
        ));
    }
    stat.steps += 1;
    stat.used += u64::from(want.used);
    *stat.by_n.entry(want.n).or_insert(0) += 1;
    Ok(())
}

fn check_coupled_walk(eng: &mut Qwen3Engine, base: u32) -> Result<(), String> {
    let Some(rt) = eng.specdec.as_ref() else {
        return Ok(());
    };
    let Some(d) = rt.drafter.as_ref().filter(|d| d.has_coupled()) else {
        return Ok(());
    };
    let s_rows = (d.cfg.block - 1) as usize;
    let (a_sc, a_cand, a_cs, a_dr) = (
        rt.addr["blk_scores"],
        rt.addr["blk_cand"],
        rt.addr["blk_cwcs"],
        rt.addr["blk_drafts"],
    );
    let dev_p = eng.samp.as_ref().expect("on-card sampler").dev;
    if (dev_p.i[3] & crate::sampler::F_COUPLED) == 0 {
        return Ok(());
    }
    let f32s = |eng: &mut Qwen3Engine, addr: u64, n: usize| -> Result<Vec<f32>, String> {
        eng.dev
            .copy_d2h_pinned_sync(addr, &mut eng.stage_io, n * 4)
            .map_err(|e| format!("sample-check D2H: {e}"))?;
        Ok(eng.stage_io.as_slice()[..n * 4]
            .as_chunks::<4>()
            .0
            .iter()
            .map(|&c| f32::from_le_bytes(c))
            .collect())
    };
    let scores = f32s(eng, a_sc, 16 * 16 * s_rows)?;
    let cs_all = f32s(eng, a_cs, 64 * s_rows)?;
    let cs: Vec<f32> = (0..s_rows).map(|s| cs_all[s * 64]).collect();
    let cand = read_i32s(eng, a_cand, 16 * (s_rows + 1))?;
    let card = read_i32s(eng, a_dr, s_rows)?;
    let host = crate::sampler::ds_cwalk(&scores, &cand, &cs, s_rows, &dev_p, base);
    let bad = host.iter().zip(&card).filter(|(h, c)| h != c).count() as u64;
    let rt = eng.samp.as_mut().expect("on-card sampler");
    rt.walk_rows += s_rows as u64;
    rt.walk_bad += bad;
    if bad > 0 && rt.walk_bad <= 8 * s_rows as u64 {
        eprintln!(
            "[gaudium] SAMPLE-CHECK coupled walk mismatch at anchor index {base}: card {card:?}, host twin {host:?}"
        );
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn lanes_that_share_a_step_take_the_rows_that_pay_for_all_of_them() {
        let lane = |least, tokens: &[f64]| LaneShare { least, tokens: tokens.to_vec() };
        let (code, prose) = (lane(1, &[1., 1.95, 2.85, 3.7]), lane(1, &[1., 1.4, 1.45, 1.46]));
        // a step of 2 or 4 rows a lane: a base, and what each row in use adds
        let ms = |rows: usize, used: usize| [0., 0., 12., 0., 15.][rows] + 0.8 * used as f64;
        let mut w = SharedWidth::default();
        assert_eq!(w.choose(&[], &[code.clone()]), None);
        // each step is timed first, whatever it promises: with every row it may have in use, and one
        // with as few as it can
        let lanes = [code.clone(), code.clone(), prose.clone(), prose.clone()];
        for (rows, used, times) in [(2, vec![2; 4], 5), (4, vec![4; 4], 5), (4, vec![1; 4], 1)] {
            for i in 0..times {
                assert_eq!(w.choose(&[2, 4], &lanes), Some((rows, used.clone())));
                // (the first two load the step, whatever they take)
                let load = if used[0] > 1 && i < SharedWidth::LOADS { 90. } else { 0. };
                w.observe(rows, used.iter().sum(), load + ms(rows, used.iter().sum()));
            }
        }
        assert!((w.row_ms.unwrap() - 0.8).abs() < 1e-9, "{:?}", w.row_ms);
        // the drafts of the code are worth their rows, those of the prose all but the first are not
        assert_eq!(w.choose(&[2, 4], &lanes), Some((4, vec![4, 4, 2, 2])));
        assert_eq!(w.choose(&[2, 4], &[prose.clone(), prose.clone()]), Some((2, vec![2, 2])));
        // a lane keeps the rows it needs, and one without drafts has a row
        let fixed = lane(4, &[1., 1., 1., 1.]);
        assert_eq!(w.choose(&[4], &[fixed, prose.clone(), lane(1, &[1.])]), Some((4, vec![4, 2, 1])));
        // rows that give nothing are never used, though they cost nothing
        w.row_ms = Some(0.);
        assert_eq!(w.choose(&[4], &[lane(1, &[1., 1.9, 1.9, 1.9])]), Some((4, vec![2])));
        // lanes that cannot tell what a row costs are not kept waiting for it: one lane of two rows at
        // most, and lanes whose rows in use never come out the same twice
        let mut few = SharedWidth::default();
        let short = [lane(1, &[1., 1.9])];
        let taken: Vec<usize> = (0..20).map(|_| few.choose(&[2], &short).map(|(rows, used)| (few.observe(rows, used[0], 13.), used[0]).1).unwrap()).collect();
        assert_eq!(taken.iter().filter(|&&used| used == 1).count(), 3, "{taken:?}");
        let mut mixed = SharedWidth::default();
        for used in [13, 16, 15, 14, 16, 4] {
            mixed.observe(4, used, ms(4, used));
        }
        assert!((mixed.row_ms.unwrap() - 0.8).abs() < 1e-9);
        // a step not taken for long is timed again
        for _ in 0..=TreeCost::STALE {
            w.observe(2, 8, ms(2, 8));
        }
        assert_eq!(w.choose(&[2, 4], &lanes), Some((4, vec![4; 4])));
    }

    /// Drafts stop where they give less than steps of one row, and come back where they give more.
    #[test]
    fn lanes_draft_while_that_gives_more_tokens_a_millisecond() {
        // a step of one row, and a round of two rows with its drafters, by the lanes that write
        let ms = |rows: usize, lanes: usize| if rows == 2 { 25. + 2. * lanes as f64 } else { 25. + lanes as f64 };
        // tokens a lane of a round: more or less than what makes both ways equal
        let equal = |lanes| ms(2, lanes) / ms(1, lanes);
        let run = |w: &mut SharedWidth, (plain, lanes): (usize, usize), worth: f64, steps: usize| -> (usize, f64) {
            let (mut rounds, mut lost) = (0, 0.);
            let mut before = true;
            for i in 0..steps {
                let drafts = w.drafts(plain, &(0..lanes).collect::<Vec<_>>());
                let (rows, took) = if drafts { (2, ms(2, lanes)) } else { (plain, ms(1, lanes)) };
                if drafts {
                    // (the round behind a step without drafts has none to verify)
                    let tokens = if before { equal(lanes) * worth * [0.8, 1.2][i % 2] } else { 1. };
                    if before {
                        w.drafted((plain, lanes), rows, tokens, took);
                    }
                    lost += took * (1. - tokens / equal(lanes));
                    rounds += 1;
                }
                w.observe(rows, if drafts { 2 * lanes } else { lanes }, took);
                before = drafts;
            }
            (rounds, lost / (steps as f64 * ms(1, lanes)))
        };
        for at in [(1, 32), (1, 8), (1, 1), (SharedWidth::OWN_ROW, 1)] {
            let mut w = SharedWidth::default();
            // code: only the steps that time the plain one
            let timed = SharedWidth::LOADS + WidthPolicy::MIN_TIMED;
            assert_eq!(run(&mut w, at, 1.3, 2000).0, 2000 - timed, "{at:?}");
            // prose: a trial now and then, which costs a fiftieth
            run(&mut w, at, 0.8, 200);
            let (rounds, lost) = run(&mut w, at, 0.8, 20_000);
            assert!((LanePace::TRIAL as usize..2000).contains(&rounds) && lost < 0.025, "{at:?}: {rounds} rounds, {lost}");
            // code again: the next trial finds it
            assert!(w.pays[usize::from(at.1 > 1)].paused.is_some() || run(&mut w, at, 0.8, 60).0 < 60);
            run(&mut w, at, 1.3, 1000);
            assert_eq!(run(&mut w, at, 1.3, 1000).0, 1000, "{at:?}");
        }
        // what is worth the same stays as it is, but for the plain step's time, which is taken again
        // now and then
        let mut w = SharedWidth::default();
        run(&mut w, (1, 8), 1.02, 100);
        let (rounds, _) = run(&mut w, (1, 8), 1.02, 5000);
        assert!((4900..5000).contains(&rounds), "{rounds}");
        // other requests end a pause early, as soon as none of those it was made for writes
        let mut w = SharedWidth::default();
        let all: Vec<usize> = (0..8).collect();
        run(&mut w, (1, 8), 0.5, 100);
        w.clock += 1e9;
        run(&mut w, (1, 8), 0.5, 20);
        w.clock += 1e9;
        run(&mut w, (1, 8), 0.5, 20);
        // (three trials in a row that failed: the longest wait)
        let Some(Pause { since, wait, others, .. }) = w.pays[1].paused.clone() else { panic!("drafts that are worth half go on") };
        assert!((others / wait - SharedWidth::FIRST).abs() < 1e-9);
        w.clock = since + 1.2 * others;
        (0..7).for_each(|lane| w.begins(lane));
        assert!(!w.drafts(1, &all) && w.clone().drafts(1, &all[..7]));
        w.begins(7);
        assert!(w.clone().drafts(1, &all));
        w.clock = since + 0.8 * others;
        assert!(!w.drafts(1, &all));
        // a lane alone and several are weighed apart
        run(&mut w, (1, 8), 0.5, 100);
        run(&mut w, (1, 1), 1.3, 100);
        assert!(w.pays[1].paused.is_some() && w.pays[0].paused.is_none());
    }

    #[test]
    fn the_output_norm_calls_take_whole_slots_within_the_limit() {
        // today's 8 narrow lanes (8 rows each) give two calls of 32 rows
        assert_eq!(post_call_groups(&[8; 8], GDN_POST_ROWS), vec![0..4, 4..8]);
        // a wide slot first (16 rows), then narrow ones
        assert_eq!(post_call_groups(&[16, 8, 8, 8, 8], GDN_POST_ROWS), vec![0..3, 3..5]);
        assert_eq!(post_call_groups(&[32, 32], GDN_POST_ROWS), vec![0..1, 1..2]);
        assert_eq!(post_call_groups(&[8], GDN_POST_ROWS), vec![0..1]);
        // every slot of every list of 1 to 5 slots of 1 to SPEC_MAX_ROWS rows lands in exactly one
        // call, in order, and no call passes the limit
        let ws = [1u64, 7, 8, 16, 17, 31, SPEC_MAX_ROWS];
        let mut lists: Vec<Vec<u64>> = Vec::new();
        let mut level: Vec<Vec<u64>> = vec![Vec::new()];
        for _ in 0..5 {
            level = level
                .iter()
                .flat_map(|l| ws.iter().map(move |&w| [l.as_slice(), &[w]].concat()))
                .collect();
            lists.extend(level.iter().cloned());
        }
        for widths in &lists {
            let groups = post_call_groups(widths, GDN_POST_ROWS);
            assert_eq!(groups.first().map(|g| g.start), Some(0), "{widths:?}");
            assert_eq!(groups.last().map(|g| g.end), Some(widths.len()), "{widths:?}");
            for pair in groups.windows(2) {
                assert_eq!(pair[0].end, pair[1].start, "{widths:?}");
            }
            for g in &groups {
                assert!(!g.is_empty(), "{widths:?}");
                assert!(widths[g.clone()].iter().sum::<u64>() <= GDN_POST_ROWS, "{widths:?}");
            }
        }
    }

    fn qwen38_27b_spec() -> ModelSpec {
        let cfg = r#"{
          "architectures": ["Qwen3_5ForConditionalGeneration"],
          "model_type": "qwen3_5",
          "text_config": {
            "model_type": "qwen3_5_text",
            "hidden_size": 5120,
            "intermediate_size": 17408,
            "num_hidden_layers": 64,
            "num_attention_heads": 24,
            "num_key_value_heads": 4,
            "head_dim": 256,
            "vocab_size": 248320,
            "rms_norm_eps": 1e-6,
            "full_attention_interval": 4,
            "linear_num_key_heads": 16,
            "linear_num_value_heads": 48,
            "linear_key_head_dim": 128,
            "linear_value_head_dim": 128,
            "linear_conv_kernel_dim": 4,
            "rope_parameters": {"rope_theta": 10000000.0, "partial_rotary_factor": 0.25}
          }
        }"#;
        ModelSpec::from_config_json(cfg).unwrap()
    }

    fn qwen3_8b_spec() -> ModelSpec {
        let cfg = r#"{
          "model_type": "qwen3",
          "hidden_size": 4096,
          "intermediate_size": 12288,
          "num_hidden_layers": 36,
          "num_attention_heads": 32,
          "num_key_value_heads": 8,
          "head_dim": 128,
          "vocab_size": 151936,
          "rms_norm_eps": 1e-6,
          "rope_theta": 1000000.0,
          "tie_word_embeddings": false
        }"#;
        ModelSpec::from_config_json(cfg).unwrap()
    }

    #[test]
    fn chain_accept_is_the_longest_matching_prefix() {
        // ids[0] = last token, ids[1..] = drafts; tokens[i] = argmax after row i
        assert_eq!(chain_accept(&[5, 6, 7, 8], &[6, 7, 8, 9]), 3);
        assert_eq!(chain_accept(&[5, 6, 7, 8], &[6, 9, 8, 9]), 1);
        assert_eq!(chain_accept(&[5, 6, 7, 8], &[0, 7, 8, 9]), 0);
        assert_eq!(chain_accept(&[5], &[6]), 0);
        // a later match after a miss must not extend the prefix
        assert_eq!(chain_accept(&[5, 1, 7, 8], &[6, 7, 8, 9]), 0);
    }

    /// [host picks] A toy vocabulary for the host-pick tests: the 128 single bytes, then an end
    /// token (`HP_END`).
    const HP_END: i32 = 128;

    fn hp_params(schema: &str, temperature: f32) -> Qwen3GenParams {
        use crate::grammar::vocab::{Kind, TokenTable};
        let mut bytes: Vec<Vec<u8>> = (0u8..128).map(|b| vec![b]).collect();
        let mut kinds = vec![Kind::Text; bytes.len()];
        bytes.push(Vec::new());
        kinds.push(Kind::End);
        let table = std::sync::Arc::new(TokenTable::new(bytes, kinds));
        let g = crate::grammar::build::schema_doc(&crate::json::parse_json(schema).unwrap()).unwrap();
        let start = g.start().unwrap();
        let plan = crate::grammar::constraint::Plan::new(g, table, None, start, "test".into());
        let mut p = Qwen3GenParams {
            grammar: Some(std::sync::Arc::new(plan)),
            temperature,
            seed: 5,
            ..Default::default()
        };
        p.penalties.vocab = (HP_END + 1) as u64;
        p
    }

    /// The scripted target: the logits row at sequence index `pos` (it depends on the index
    /// only, as the target's would on an agreed prefix). Its argmax is `want[pos]` (a byte the
    /// grammar may refuse); every byte has a distinct lower score, so a mask leaves one best.
    fn hp_row(want: &[i32], pos: u64) -> Vec<u16> {
        let top = want.get(pos as usize).copied().unwrap_or(HP_END);
        (0..=HP_END)
            .map(|t| {
                // (the end token is every row's second choice: a refused top ends the reply
                // where the grammar lets it end)
                let v = if t == top {
                    12.0
                } else if t == HP_END {
                    11.0
                } else {
                    (t % 37) as f32 * 0.25 - (t / 37) as f32
                };
                crate::fp8::f32_to_bf16_rne(v)
            })
            .collect()
    }

    /// The `K = 0` stream of a host-picked request: one row at a time, each picked by the shared
    /// per-position pick, until the end token or `n` tokens.
    fn hp_k0(params: &Qwen3GenParams, want: &[i32], start: u64, n: usize) -> Vec<i32> {
        let mut r = super::super::direct::Readout::new(params, start as usize, (HP_END + 1) as u64);
        let mut rep = Qwen3GenReport::default();
        let mut out = Vec::new();
        for i in 0..n as u64 {
            let mut row = hp_row(want, start + i);
            let tok = r.pick(&mut rep, i as usize, (start + i) as u32, 0, &mut row).unwrap().token;
            out.push(tok);
            if tok == HP_END {
                break;
            }
        }
        out
    }

    /// The speculative stream of the same request: chain steps whose drafts are the target's
    /// unmasked argmax continuation (what a drafter that never sees the mask proposes), the
    /// card's accept on the unmasked argmax, and the host's picks and fix on top. Returns the
    /// tokens, the rows picked, and the steps the host corrected.
    fn hp_spec(params: &Qwen3GenParams, want: &[i32], start: u64, n: usize, k: usize) -> (Vec<i32>, usize, usize) {
        let mut r = super::super::direct::Readout::new(params, start as usize, (HP_END + 1) as u64);
        let mut rep = Qwen3GenReport::default();
        // the first token: the prefill's row, picked by the K = 0 rule
        let mut row = hp_row(want, start);
        let first = r.pick(&mut rep, 0, start as u32, 0, &mut row).unwrap().token;
        let mut out = vec![first];
        let (mut picked, mut fixed) = (1, 0);
        // `cursor`: sequence index of the step's row 0 (the last token emitted)
        let mut cursor = start;
        while out.len() < n && *out.last().unwrap() != HP_END {
            let mut ids = vec![*out.last().unwrap()];
            for j in 1..=k as u64 {
                ids.push(want.get((cursor + j) as usize).copied().unwrap_or(HP_END));
            }
            let card = chain_emit::<()>(&ids, |i| {
                Ok(want.get((cursor + i as u64 + 1) as usize).copied().unwrap_or(HP_END))
            })
            .unwrap();
            let room = (n - out.len()).min(ids.len());
            let index0 = out.len();
            let host = host_chain_emit(&ids[..room], |t| t == HP_END, |i| {
                picked += 1;
                let pos = cursor + i as u64 + 1;
                let mut row = hp_row(want, pos);
                Ok(r.pick(&mut rep, index0 + i, pos as u32, 0, &mut row)?.token)
            })
            .unwrap();
            if let Some((a, next, anchor)) = host_fix(&card, &host, cursor, ids.len() as u64).unwrap() {
                fixed += 1;
                assert_eq!((a, next, anchor), (host.len() as u64 - 1, cursor + host.len() as u64, *host.last().unwrap()));
            }
            cursor += host.len() as u64;
            out.extend_from_slice(&host);
        }
        (out, picked, fixed)
    }

    /// [host picks] A grammar that refuses the drafts in the middle of a step: the host's picks
    /// stop the step at the first refused draft, the next step resumes from the host's token,
    /// and the stream equals the `K = 0` stream of the same request, greedy and sampled.
    #[test]
    fn host_picks_keep_the_k0_stream_when_the_grammar_refuses_a_draft() {
        // the target wants `"abXd"` then text; the grammar admits only `"ab` + c or d + `"`
        let mut want = vec![b' ' as i32; 10];
        for (i, b) in b"\"abXd\"zz".iter().enumerate() {
            want[i] = *b as i32;
        }
        for temperature in [0.0, 0.7] {
            let params = hp_params(r#"{"enum":["abc","abd"]}"#, temperature);
            let k0 = hp_k0(&params, &want, 0, 16);
            assert_eq!(*k0.last().unwrap(), HP_END, "{k0:?}");
            for k in [1, 3, 7] {
                let (spec, picked, fixed) = hp_spec(&params, &want, 0, 16, k);
                assert_eq!(spec, k0, "T={temperature} k={k}");
                // a row is picked once per emitted token: never one past a miss
                assert_eq!(picked, spec.len(), "T={temperature} k={k}");
                assert!(fixed > 0, "the card's unmasked accept differs somewhere");
            }
        }
        // greedy: `X` is refused, its best admitted byte is the grammar's `c` or `d`
        let k0 = hp_k0(&hp_params(r#"{"enum":["abc","abd"]}"#, 0.0), &want, 0, 16);
        assert_eq!(&k0[..3], &[b'"' as i32, b'a' as i32, b'b' as i32]);
        assert!([b'c' as i32, b'd' as i32].contains(&k0[3]));
    }

    /// [host picks] A target that pads its JSON with whitespace: the drafts propose the padding,
    /// the host's picks hold it to the grammar's whitespace bound as the `K = 0` loop does, and
    /// both streams end the document.
    #[test]
    fn host_picks_hold_whitespace_padding_to_the_k0_bound() {
        let mut want = vec![b' ' as i32; 48];
        want[0] = b'{' as i32;
        want[1] = b'\n' as i32;
        let schema = r#"{"type":"object","properties":{"a":{"type":"integer","maximum":9}},"required":["a"]}"#;
        let params = hp_params(schema, 0.0);
        let k0 = hp_k0(&params, &want, 0, 48);
        assert_eq!(*k0.last().unwrap(), HP_END, "{k0:?}");
        // one container open: a newline and 2 * WS_INDENT bytes of indentation, no more
        let pad = 2 * crate::grammar::WS_INDENT as usize;
        assert!(k0[2..2 + pad].iter().all(|&t| t == b' ' as i32), "{k0:?}");
        assert_ne!(k0[2 + pad], b' ' as i32, "{k0:?}");
        // and every later run is one space at most
        assert!(!k0[2 + pad..].windows(2).any(|w| w == [b' ' as i32; 2]), "{k0:?}");
        for k in [1, 3, 7] {
            let (spec, _, fixed) = hp_spec(&params, &want, 0, 48, k);
            assert_eq!(spec, k0, "k={k}");
            assert!(fixed > 0, "k={k}");
        }
    }

    /// [host picks] A grammar that ends inside a step: the end token is the step's last token,
    /// no row after it is read even when the drafts go on (or are end tokens too), and the
    /// budget limits the rows read as the `K = 0` loop's would.
    #[test]
    fn host_picks_end_inside_a_step_and_read_no_row_past_it() {
        let mut want = vec![b'7' as i32; 12];
        want[0] = b'4' as i32;
        let params = hp_params(r#"{"type":"integer","maximum":99,"minimum":10}"#, 0.0);
        let k0 = hp_k0(&params, &want, 0, 16);
        let (spec, picked, _) = hp_spec(&params, &want, 0, 16, 7);
        assert_eq!(spec, k0);
        assert_eq!(*spec.last().unwrap(), HP_END, "{spec:?}");
        assert_eq!(picked, spec.len());
        // drafts that are end tokens after the end: the pick stops at the first
        let mut calls = 0;
        let toks = host_chain_emit(&[5, HP_END, HP_END, HP_END], |t| t == HP_END, |i| {
            calls += 1;
            Ok([HP_END, HP_END, HP_END, HP_END][i])
        })
        .unwrap();
        assert_eq!((toks, calls), (vec![HP_END], 1));
        // a budget of 2 tokens: two rows read, whatever the drafts
        let (spec2, picked2, _) = hp_spec(&params, &want, 0, 2, 7);
        assert_eq!(spec2, k0[..2].to_vec());
        assert_eq!(picked2, 2);
    }

    /// [host picks] The fix of the next step's inputs: none when the card's accept agrees, a
    /// resume row inside the step otherwise, and the history span the host's tokens take.
    #[test]
    fn a_host_fix_resumes_inside_the_step() {
        assert_eq!(host_fix(&[4, 5, 6], &[4, 5, 6], 10, 4).unwrap(), None);
        assert_eq!(host_fix(&[4, 5, 6], &[4, 9], 10, 4).unwrap(), Some((1, 12, 9)));
        // the host may keep more rows than the card's argmax did
        assert_eq!(host_fix(&[4], &[3, 5, 6], 10, 4).unwrap(), Some((2, 13, 6)));
        assert!(host_fix(&[4], &[1, 2, 3, 4, 5], 10, 4).is_err());
        assert!(host_fix(&[4], &[], 10, 4).is_err());
        assert_eq!(host_hist_span(10, 3).unwrap(), (44, 56));
        assert!(host_hist_span(u64::MAX, 1).is_err());
    }

    #[test]
    fn chain_emit_reads_rows_only_up_to_the_first_miss() {
        let rows = [6, 9, 8, 9];
        let mut read = Vec::new();
        let toks = chain_emit::<()>(&[5, 6, 7, 8], |i| {
            read.push(i);
            Ok(rows[i])
        })
        .unwrap();
        assert_eq!(toks, vec![6, 9]);
        assert_eq!(read, vec![0, 1]);
        // every draft accepted: the last row's token is the bonus
        assert_eq!(chain_emit::<()>(&[5, 6, 7], |i| Ok([6, 7, 1][i])).unwrap(), vec![6, 7, 1]);
        assert!(chain_emit::<()>(&[], |_| Ok(0)).unwrap().is_empty());
        assert_eq!(chain_accept(&[], &[1]), 0);
        assert_eq!(chain_accept(&[5, 6, 7], &[6]), 1);
        assert_eq!(chain_emit(&[5], |_| Err::<i32, _>("bad")).unwrap_err(), "bad");
    }

    #[test]
    fn hybrid_step_graph_has_rings_checkpoints_and_accept() {
        let spec = qwen38_27b_spec();
        let elfs = vec![("GAUDIUM_ACCEPTT_ELF".to_string(), "00".to_string())];
        let gb = build_spec_step_graph(&spec, 4096, 1, 16, 16, None, &elfs);
        let specs = gb.persistent_tensor_specs();
        let dims = |n: &str| specs.iter().find(|t| t.0 == n).map(|t| t.2.clone());
        assert_eq!(dims("L0_S_in"), Some(vec![64, 256, 48, 16]));
        assert_eq!(dims("L0_S_ckpt"), Some(vec![64, 256, 48, 16]));
        assert_eq!(dims("L0_cs_in"), Some(vec![10240, 3, 16]));
        assert_eq!(dims("L0_cs_ckpt"), Some(vec![10240, 3, 16]));
        assert_eq!(dims("tokens"), Some(vec![1, 16]));
        assert_eq!(dims("emitted"), Some(vec![16]));
        assert_eq!(dims("a_in"), Some(vec![1]));
        assert_eq!(
            specs.iter().filter(|t| t.0.ends_with("_S_ckpt")).count(),
            48
        );
        // a narrower step of the same family reads the same rings (same slot count)
        let gb8 = build_spec_step_graph(&spec, 4096, 1, 8, 16, None, &elfs);
        let specs8 = gb8.persistent_tensor_specs();
        let d8 = |n: &str| specs8.iter().find(|t| t.0 == n).map(|t| t.2.clone());
        assert_eq!(d8("L0_S_in"), Some(vec![64, 256, 48, 16]));
        assert_eq!(d8("L0_S_ckpt"), Some(vec![64, 256, 48, 8]));
        assert_ne!(gb.fingerprint("x"), gb8.fingerprint("x"));
        assert_eq!(
            gb.fingerprint("x"),
            build_spec_step_graph(&spec, 4096, 1, 16, 16, None, &elfs).fingerprint("x")
        );
    }

    #[test]
    fn attention_only_step_graph_has_no_state_slot() {
        let spec = qwen3_8b_spec();
        let gb = build_spec_step_graph(&spec, 8192, 2, 8, 8, None, &[]);
        let specs = gb.persistent_tensor_specs();
        assert!(!specs.iter().any(|t| t.0 == "a_in"));
        assert!(specs.iter().any(|t| t.0 == "a_out"));
        let kc = specs.iter().find(|t| t.0 == "L0_kcache").unwrap();
        assert_eq!(kc.2, vec![128, 4096, 16]);
    }

    #[test]
    fn width_policy_prefers_wide_when_drafts_hold_and_narrow_when_they_miss() {
        let mut p = WidthPolicy::new(&[7, 15]);
        // every width is timed on the card before the policy compares them, widest first
        for _ in 0..WidthPolicy::MIN_TIMED {
            assert_eq!(p.choose(4096), 15);
            p.observe(15, 15, 32.2);
        }
        for _ in 0..WidthPolicy::MIN_TIMED {
            assert_eq!(p.choose(4096), 7);
            p.observe(7, 7, 30.2);
        }
        // drafts that hold deep: the wide step wins
        for _ in 0..40 {
            p.observe(15, 15, 32.2);
        }
        assert_eq!(p.choose(4096), 15);
        // drafts that break after one token: the narrow step wins, and keeps winning while the
        // narrow steps confirm it (untested depths fall back to the pooled rate, not to a prior)
        for _ in 0..80 {
            p.observe(15, 1, 32.2);
        }
        assert_eq!(p.choose(4096), 7);
        for _ in 0..80 {
            p.observe(7, 1, 30.2);
        }
        assert_eq!(p.choose(4096), 7);
        // fully accepted narrow steps make the wide one worth it again
        for _ in 0..80 {
            p.observe(7, 7, 30.2);
        }
        assert_eq!(p.choose(4096), 15);
        // near the end of the context only widths that fit are offered
        assert_eq!(p.choose(8), 7);
        assert_eq!(p.choose(3), 0);
    }

    #[test]
    fn a_report_is_classed_by_the_walks_trust_and_the_lookup_rows() {
        let r = |trusted, lookup| GateReport {
            valid: 16,
            trusted,
            lookup,
        };
        // a block of 15 drafts: the root alone .. the whole block
        assert_eq!(signal_class(&r(1, 0), 15), 0);
        assert_eq!(signal_class(&r(2, 0), 15), 0);
        assert_eq!(signal_class(&r(3, 0), 15), 1);
        assert_eq!(signal_class(&r(4, 0), 15), 1);
        assert_eq!(signal_class(&r(5, 0), 15), 2);
        assert_eq!(signal_class(&r(8, 0), 15), 2);
        assert_eq!(signal_class(&r(9, 0), 15), 3);
        assert_eq!(signal_class(&r(15, 0), 15), 3);
        assert_eq!(signal_class(&r(16, 0), 15), 4);
        // lookup rows: at a cut chain, or after the whole block
        assert_eq!(signal_class(&r(1, 15), 15), 5);
        assert_eq!(signal_class(&r(9, 3), 15), 5);
        assert_eq!(signal_class(&r(16, 16), 15), 6);
        // the first step's "every row" report
        assert_eq!(signal_class(&r(64, 0), 15), 4);
        for t in 0..40 {
            for l in 0..3 {
                assert!(signal_class(&r(t, l), 15) < SIGNAL_CLASSES);
            }
        }
    }

    #[test]
    fn the_signal_policy_learns_each_kind_of_report_on_its_own() {
        let all = |_: u64| true;
        let mut base = WidthPolicy::new(&[7, 15, 31]);
        for &(k, ms) in &[(31u64, 25.0), (15, 20.6), (7, 18.9)] {
            for _ in 0..WidthPolicy::MIN_TIMED {
                base.observe(k, 2, ms);
            }
        }
        let mut p = SignalPolicy::new(base);
        // prose: the walk trusts little and two drafts hold; copied text: lookup rows hold
        for _ in 0..60 {
            let k = p.choose(Some(0), 4096, &[], &all);
            p.observe(Some(0), k, 2.min(k as usize), [18.9, 20.6, 25.0][(k as usize) / 15]);
            let k = p.choose(Some(5), 4096, &[], &all);
            p.observe(Some(5), k, k as usize, [18.9, 20.6, 25.0][(k as usize) / 15]);
        }
        assert_eq!(p.choose(Some(0), 4096, &[], &all), 7);
        assert_eq!(p.choose(Some(5), 4096, &[], &all), 31);
        // a kind not seen yet: the lookup kinds start from their prior (wide), the walk's kinds
        // from what the request has shown
        assert_eq!(p.choose(Some(6), 4096, &[], &all), 31);
        let seen = p.choose(None, 4096, &[], &all);
        assert_eq!(p.choose(Some(2), 4096, &[], &all), seen);
        // room and the verify area still bound the choice
        assert_eq!(p.choose(Some(5), 20, &[], &all), 15);
        assert_eq!(p.choose(Some(5), 4096, &[], &|k| k < 31), 15);
        assert_eq!(p.choose(Some(5), 4096, &[], &|_| false), 0);
        // the counts the report line prints
        assert_eq!(p.seen[0].0, 60);
        assert_eq!(p.seen[5].2, p.seen[5].1);
    }

    #[test]
    fn the_branch_threshold_follows_how_the_branchs_rows_fare() {
        let rows = |trusted, lookup| GateReport {
            valid: 16,
            trusted,
            lookup,
        };
        use crate::verified::LookupMode::{LookCut, LookRoot};
        let mut b = BranchThreshold::new(16, 8, LookRoot);
        assert_eq!(b.now, 16);
        // steps without lookup rows, or with lookup rows after a whole block, say nothing
        assert_eq!(b.observe(&rows(3, 0), 15, 31, 15), None);
        assert_eq!(b.observe(&rows(16, 16), 15, 31, 31), None);
        assert_eq!(b.now, 16);
        // a copy: the branch's rows are accepted, the low threshold is taken at once
        assert_eq!(b.observe(&rows(2, 15), 15, 31, 12), Some(8));
        assert_eq!(b.observe(&rows(2, 15), 15, 31, 15), None);
        // one miss among hits changes nothing; a run of misses returns to the strict one
        assert_eq!(b.observe(&rows(2, 15), 15, 31, 0), None);
        assert_eq!(b.now, 8);
        let mut back = None;
        for _ in 0..6 {
            back = back.or(b.observe(&rows(1, 15), 15, 31, 1));
        }
        assert_eq!((back, b.now, b.changes), (Some(16), 16, 2));
        // prose: a branch whose rows miss from the start never leaves the strict threshold
        let mut p = BranchThreshold::new(16, 8, LookRoot);
        for _ in 0..10 {
            assert_eq!(p.observe(&rows(2, 15), 15, 31, 2), None);
        }
        assert_eq!((p.now, p.changes), (16, 0));
        // a low threshold at or above the strict one is one fixed threshold
        let mut f = BranchThreshold::new(8, 16, LookRoot);
        assert_eq!(f.observe(&rows(2, 15), 15, 31, 15), None);
        assert_eq!(f.now, 8);
        // the cut mode keeps the drafts the walk trusts in front of the lookup rows: a step that
        // accepts those seven and no lookup row says the match failed, however many it accepted
        let mut c = BranchThreshold::new(16, 8, LookCut);
        for _ in 0..10 {
            assert_eq!(c.observe(&rows(8, 8), 15, 31, 7), None);
        }
        assert_eq!((c.now, c.changes), (16, 0));
        // and lookup rows accepted behind them count as in the root mode
        let mut c = BranchThreshold::new(16, 8, LookCut);
        assert_eq!(c.observe(&rows(8, 8), 15, 31, 15), Some(8));
        // a step that tested no lookup row says nothing: a 7-draft step ends where the lookup
        // rows begin, and a chain that broke at the third kept draft never reached them
        for _ in 0..10 {
            assert_eq!(c.observe(&rows(8, 8), 15, 7, 7), None);
            assert_eq!(c.observe(&rows(8, 8), 15, 31, 2), None);
        }
        assert_eq!((c.now, c.changes), (8, 1));
    }

    #[test]
    fn a_width_whose_first_launch_loads_its_recipe_is_not_priced_out() {
        // every width's first launch loads its recipe (60 ms); the wide step is the best one
        let ms = |k: u64| 10.0 + 0.5 * k as f64;
        let mut p = WidthPolicy::new(&[3, 5, 7]);
        let mut cold = std::collections::BTreeSet::new();
        let mut last = 0;
        for _ in 0..12 {
            last = p.choose(64);
            p.observe(last, last as usize, if cold.insert(last) { 60.0 } else { ms(last) });
        }
        assert_eq!(last, 7);
    }

    #[test]
    fn a_width_timed_at_another_context_is_timed_again() {
        // timed at a long context, where a row is dear
        let mut p = WidthPolicy::new(&[3, 7]);
        for _ in 0..40 {
            let k = p.choose(64);
            p.observe(k, 2, if k == 7 { 80.0 } else { 30.0 });
        }
        // the next request runs at a short one, and its drafts hold
        let mut p = WidthPolicy::with_cost(&[3, 7], p.into_cost());
        let mut ks = Vec::new();
        for _ in 0..600 {
            let k = p.choose(64);
            p.observe(k, k as usize, if k == 7 { 14.0 } else { 12.0 });
            ks.push(k);
        }
        // and the best width is left only to time the other one
        let probes = ks[300..].iter().filter(|&&k| k != 7).count();
        assert!(probes <= 3, "{probes}");
    }

    #[test]
    fn a_lazy_policy_times_the_two_narrowest_widths_and_draws_a_line_for_the_wider() {
        let all = |_: u64| true;
        let mut p = SignalPolicy::new(WidthPolicy::new(&[7, 15, 31]));
        p.lazy_wide = true;
        // a long context: 27 ms and 1.6 ms per row; two drafts hold
        let ms = |k: u64| 27.0 + 1.6 * (k + 1) as f64;
        let mut launched = Vec::new();
        for _ in 0..12 {
            let k = p.choose(None, 4096, &[], &all);
            launched.push(k);
            p.observe(None, k, 2.min(k as usize), ms(k));
        }
        // the 15-wide and the 7-wide step are timed three times each; the 31-wide never runs
        assert_eq!(launched[..6], [15, 15, 15, 7, 7, 7]);
        assert!(!launched.contains(&31), "{launched:?}");
        let line = p.base.cost_extrapolated();
        let t31 = line.measured["chain31"].0;
        assert!((t31 - ms(31)).abs() < 0.01, "{t31}");
        // a report under which the drafts hold still reaches the wide step (at this row cost
        // by way of the 15-wide one), and its own time then replaces the line's
        let mut ks = Vec::new();
        for _ in 0..12 {
            let k = p.choose(Some(6), 4096, &[], &all);
            ks.push(k);
            p.observe(Some(6), k, k as usize, if k == 31 { 70.0 } else { ms(k) });
        }
        assert_eq!(ks[0], 15, "{ks:?}");
        assert!(ks[6..].iter().all(|&k| k == 31), "{ks:?}");
        assert!((p.base.cost_extrapolated().measured["chain31"].0 - 70.0).abs() < 0.01);
        // the plain policy still times every width, widest first
        let q = SignalPolicy::new(WidthPolicy::new(&[7, 15, 31]));
        assert_eq!(q.choose(None, 4096, &[], &all), 31);
    }

    #[test]
    fn where_lookup_rows_miss_the_signal_policy_stops_launching_wide() {
        let all = |_: u64| true;
        let mut base = WidthPolicy::new(&[7, 15, 31]);
        // a long context: a row costs 1.6 ms
        let ms = |k: u64| 27.0 + 1.6 * (k + 1) as f64;
        for &k in &[31u64, 15, 7] {
            for _ in 0..WidthPolicy::MIN_TIMED {
                base.observe(k, 3, ms(k));
            }
        }
        let mut p = SignalPolicy::new(base);
        let mut wide = 0;
        for i in 0..40 {
            let k = p.choose(Some(5), 4096, &[], &all);
            if i >= 20 && k == 31 {
                wide += 1;
            }
            p.observe(Some(5), k, 1, ms(k));
        }
        assert_eq!(wide, 0, "the prior is unlearned within twenty steps");
    }

    #[test]
    fn the_padded_rows_of_a_tap_buffer() {
        use crate::verified::{dt_pad_bytes, dt_pad_from};
        // 46 rows that the routed-experts recipe ran as 64, 2048 features of two bytes
        assert_eq!(dt_pad_from(46, 64, 4096), 46 * 4096);
        assert_eq!(dt_pad_bytes(46, 64, 4096), 18 * 4096);
        // nothing past the tile's own rows: nothing to zero
        assert_eq!(dt_pad_bytes(256, 256, 4096), 0);
    }

    #[test]
    fn wide_steps_run_while_their_rows_times_chunks_stay_in_the_area() {
        use crate::verified::{ds_area_chunks, ds_step_in_area, ds_verify_area};
        // 12 rows at the full context of 64 chunks (262144 tokens)
        let area = ds_verify_area(12, 64);
        assert_eq!(ds_area_chunks(32, area, 64), 24);
        assert_eq!(ds_area_chunks(16, area, 64), 48);
        assert_eq!(ds_area_chunks(12, area, 64), 64);
        assert_eq!(ds_area_chunks(8, area, 64), 64);
        assert_eq!(ds_area_chunks(1, area, 64), 64);
        assert!(ds_step_in_area(32, 24, area) && !ds_step_in_area(32, 25, area));
        assert!(ds_step_in_area(16, 48, area) && !ds_step_in_area(16, 49, area));
        // without a limit (the widest step's own area) every width runs everywhere
        let full = ds_verify_area(32, 64);
        for t in [1, 8, 16, 32] {
            assert_eq!(ds_area_chunks(t, full, 64), 64);
        }
        // a context too short for a width at all
        assert_eq!(ds_area_chunks(32, ds_verify_area(12, 2), 2), 0);
    }

    #[test]
    fn only_the_verify_scores_and_probabilities_share_the_prefill_scratch() {
        for n in ["L3_scores", "L11_P", "L63_scores"] {
            assert!(is_step_transient(n), "{n}");
        }
        // what a later launch or the host reads stays in the step arena, and so do the lanes'
        // and the drafter's buffers
        for n in [
            "L3_kcache", "L3_stats", "L3_qb", "L3_ao_part", "L_scores", "Lx_P", "logits", "tokens",
            "blk_scores", "D0_scores", "s1_L3_scores", "sp_ids0", "L3_Px", "scores",
        ] {
            assert!(!is_step_transient(n), "{n}");
        }
        // the step graph's own names: scores and P are now graph intermediates in workspace
        // rather than persistent tensors, so none need the prefill scratch region.
        let spec = qwen38_27b_spec();
        let gb = build_spec_step_graph(&spec, 8192, 2, 16, 16, None, &[]);
        let shared: Vec<String> = gb
            .persistent_tensor_specs()
            .into_iter()
            .map(|t| t.0)
            .filter(|n| is_step_transient(n))
            .collect();
        assert_eq!(shared.len(), 0, "{shared:?}");
        assert_eq!(crate::verified::ds_shared_scratch(5, 9), 9);
        assert_eq!(crate::verified::ds_shared_scratch(9, 5), 9);
        // the layout inside the region: unit-aligned starts, at least one unit each
        use crate::verified::{ds_shared_at, ds_shared_end, ds_shared_fits};
        let (a0, e0) = (ds_shared_at(0), ds_shared_end(ds_shared_at(0), 100));
        let a1 = ds_shared_at(e0);
        let e1 = ds_shared_end(a1, 300);
        assert_eq!((a0, e0, a1, e1, ds_shared_at(e1)), (0, 256, 256, 556, 768));
        assert!(ds_shared_fits(768, 768) && !ds_shared_fits(769, 768));
        // a buffer of no bytes still takes a unit (no two buffers at one address)
        assert_eq!(ds_shared_end(256, 0), 512);
        // who may share: one stream, steps whose shared buffers hold nothing between launches
        use crate::verified::ds_share_allowed;
        assert!(ds_share_allowed(1, true));
        assert!(!ds_share_allowed(2, true) && !ds_share_allowed(1, false));
    }

    #[test]
    fn a_step_with_a_history_leaves_one_position_of_the_context_free() {
        use crate::verified::ds_step_room;
        // without lookup rows a step may end at the context's last position
        assert_eq!((ds_step_room(32, false), ds_step_room(1, false), ds_step_room(0, false)), (32, 1, 0));
        // with them the history takes one more element than the step has rows
        assert_eq!((ds_step_room(32, true), ds_step_room(1, true), ds_step_room(0, true)), (31, 0, 0));
    }

    #[test]
    fn a_listed_step_has_an_id_for_every_row() {
        use crate::verified::ds_width_in_step;
        // a block of 16 rows alone, and with 16 lookup rows after it
        assert!(ds_width_in_step(16, 16, 0) && !ds_width_in_step(17, 16, 0));
        assert!(ds_width_in_step(32, 16, 16) && !ds_width_in_step(33, 16, 16));
        assert!(ds_width_in_step(8, 16, 0));
    }

    #[test]
    fn mtp_widening_goes_one_listed_width_per_step() {
        let ks = [6u64, 4, 3, 2, 1];
        // narrower or equal: at once
        assert_eq!(mtp_next_drafts(&ks, 4, 2), 2);
        assert_eq!(mtp_next_drafts(&ks, 4, 4), 4);
        // wider: the next listed width above the verified one, never past the wanted one
        assert_eq!(mtp_next_drafts(&ks, 1, 6), 2);
        assert_eq!(mtp_next_drafts(&ks, 4, 6), 6);
        assert_eq!(mtp_next_drafts(&ks, 2, 3), 3);
        // the 1-row fallback drafts nothing
        assert_eq!(mtp_next_drafts(&ks, 0, 6), 0);
        // a single width never widens
        assert_eq!(mtp_next_drafts(&[4], 4, 4), 4);
        // a step verifies `min(drafted, wanted)`, so `wanted >= verified`: every reachable pair
        // is a fixed-width step or the one widen step of its width
        let mut keys = std::collections::BTreeSet::new();
        for &k in &ks {
            for &w in ks.iter().filter(|&&w| w >= k) {
                keys.insert(mtp_step_key(k + 1, mtp_next_drafts(&ks, k, w)));
            }
        }
        assert_eq!(keys.len(), ks.len() + (ks.len() - 1));
    }

    #[test]
    fn mtp_step_keys_carry_rows_and_drafts() {
        // the fixed-width step keeps the plain row count every other method uses
        for t in 1..=SPEC_MAX_ROWS {
            assert_eq!(mtp_step_key(t, t - 1), t);
            assert_eq!(mtp_key_parts(t), (t, t - 1));
        }
        for t in 2..=SPEC_MAX_ROWS {
            for kd in 1..=mtp::MTP_MAX_DRAFTS {
                let key = mtp_step_key(t, kd);
                assert_eq!(mtp_key_parts(key), (t, kd));
                assert_eq!(key == t, kd + 1 == t);
            }
        }
    }

    #[test]
    fn width_policy_times_each_width_once_per_engine_and_counts_launches_in_flight() {
        // launches still in flight count towards a width's timing
        let mut p = WidthPolicy::new(&[7, 15]);
        assert_eq!(p.choose_with_pending(4096, &[]), 15);
        assert_eq!(p.choose_with_pending(4096, &[15, 15]), 15);
        assert_eq!(p.choose_with_pending(4096, &[15, 15, 15]), 7);
        p.observe(15, 15, 20.9);
        assert_eq!(p.choose_with_pending(4096, &[15, 15]), 7);
        for _ in 0..2 {
            p.observe(15, 15, 20.9);
        }
        for _ in 0..WidthPolicy::MIN_TIMED {
            p.observe(7, 7, 18.8);
        }
        // the next request starts from the measured times: no width is launched just to be timed,
        // and with no acceptance seen yet the narrow step is the better bet at these costs
        let mut q = WidthPolicy::with_cost(&[7, 15], p.into_cost());
        assert_eq!(q.choose(4096), 7);
        // drafts that hold through the narrow block make the wide step worth its rows at once
        q.observe(7, 7, 18.8);
        q.observe(7, 7, 18.8);
        assert_eq!(q.choose(4096), 15);
        // drafts that break early keep it narrow
        let mut r = WidthPolicy::with_cost(&[7, 15], q.into_cost());
        for _ in 0..4 {
            r.observe(7, 1, 18.8);
        }
        assert_eq!(r.choose(4096), 7);
    }

    #[test]
    fn width_policy_forgets_old_estimates_of_positions_it_no_longer_tests() {
        let mut p = WidthPolicy::new(&[7, 15]);
        for _ in 0..WidthPolicy::MIN_TIMED {
            p.observe(15, 15, 20.9);
            p.observe(7, 7, 18.8);
        }
        // the drafts break right after the narrow block for a while: position 8's own estimate
        // sinks and the wide step is not worth its rows
        for _ in 0..30 {
            p.observe(15, 7, 20.9);
        }
        assert_eq!(p.choose(4096), 7);
        // narrow steps that are fully accepted never test positions 8..15 again; while the old
        // estimates are fresh they keep the policy narrow ...
        for _ in 0..10 {
            p.observe(7, 7, 18.8);
        }
        assert_eq!(p.choose(4096), 7);
        // ... and once they have expired the pooled rate of the positions still tested stands in
        for _ in 0..WidthPolicy::MAX_AGE {
            p.observe(7, 7, 18.8);
        }
        assert_eq!(p.choose(4096), 15);
    }

    #[test]
    fn stats_report_conditional_acceptance_per_position() {
        let s = SpecStats {
            launches: 4,
            emitted: 0,
            accept_hist: vec![1, 1, 2],
            verified: vec![4, 4],
            widths: BTreeMap::new(),
            host_ms: [0.0; 3],
            drain_ms: 0.0,
        };
        assert_eq!(s.accept_per_pos(), vec![0.75, 0.5]);
    }

    #[test]
    fn step_chunk_eager_defers_intermediate_chunks_on_large_contexts() {
        use crate::verified::step_chunk_eager;
        // Large context (64 chunks): only endpoints 1 and 64 are eager unless compile_all is set.
        let large: Vec<u64> = (1..=64)
            .filter(|&n| step_chunk_eager(n, 64, false, true))
            .collect();
        assert_eq!(large, vec![1, 64]);
        // Small context (<= 8 chunks) with small_all=true: every chunk is eager.
        let small: Vec<u64> = (1..=8)
            .filter(|&n| step_chunk_eager(n, 8, false, true))
            .collect();
        assert_eq!(small, (1..=8).collect::<Vec<_>>());
        // Small context with small_all=false (e.g. plain step recipes when spec is on): endpoints only.
        let small_spec: Vec<u64> = (1..=8)
            .filter(|&n| step_chunk_eager(n, 8, false, false))
            .collect();
        assert_eq!(small_spec, vec![1, 8]);
        // compile_all covers the full range regardless of context size.
        let all: Vec<u64> = (1..=64)
            .filter(|&n| step_chunk_eager(n, 64, true, false))
            .collect();
        assert_eq!(all, (1..=64).collect::<Vec<_>>());
        // Out-of-range chunks are always refused.
        assert!(!step_chunk_eager(0, 64, true, true));
        assert!(!step_chunk_eager(65, 64, true, true));
    }

    #[test]
    fn width_policy_k137_selects_middle_width_and_observe_acceptance_preserves_cost() {
        let mut p = WidthPolicy::new(&[1, 3, 7]);
        // Time each width with realistic Qwen4-35B-A3B-FP8 Wave MME latencies:
        // K=1 (~11.3 ms), K=3 (~12.6 ms), K=7 (~17.0 ms), ~55% per-position acceptance.
        for _ in 0..WidthPolicy::MIN_TIMED {
            p.observe(7, 1, 17.0);
            p.observe(3, 1, 12.6);
            p.observe(1, 1, 11.3);
        }
        // Multi-lane acceptance observations must never corrupt measured solo step costs.
        for step in 0..20 {
            let acc = if step % 2 == 0 { 2 } else { 1 };
            p.observe_acceptance(3, acc);
        }
        // At ~55% acceptance, K=3 (~1.95 tok / 12.6 ms = 0.155 tok/ms) beats both
        // K=1 (~1.55 / 11.3 = 0.137) and K=7 (~2.15 / 17.0 = 0.126).
        assert_eq!(p.choose(8), 3, "mid-acceptance should pick K=3 instead of clamping to K=1");
        // If observe_acceptance had written 0.0 ms into cost, K=3's timed cost would have dropped.
        let cost = p.into_cost();
        assert!(
            cost.measured["chain3"].0 >= 12.0,
            "observe_acceptance must not overwrite solo latency with 0.0: {:?}",
            cost.measured
        );
    }
}
