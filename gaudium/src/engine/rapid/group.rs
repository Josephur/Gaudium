//! Card-free validation for a single ordered set of workers and the evidence they return.
use super::plan::{self, Phase, Trial, Weights};
use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};

pub const MAX_CARDS: usize = 8;
pub const MAX_ROUNDS: usize = 16;

// TODO(proof #1217): a complete group contains exactly one distinct physical device per requested rank.
pub fn check_cards<T: Ord>(count: usize, devices: &[T]) -> Result<(), String> {
    if !(1..=MAX_CARDS).contains(&count)
        || devices.len() != count
        || devices.iter().collect::<BTreeSet<_>>().len() != count
    {
        return Err(format!(
            "expected {count} different PCI cards in one grant (1..={MAX_CARDS})"
        ));
    }
    Ok(())
}

// TODO(proof #1217): a barrier completes only after exactly one matching acknowledgement per live worker, in rank order.
pub fn receipt<'a>(raw: &'a str, rank: usize, pid: u32, step: u64) -> Result<&'a str, String> {
    raw.strip_prefix(&format!("{rank} {pid} {step}\t"))
        .filter(|_| pid != 0 && step != 0 && rank < MAX_CARDS)
        .ok_or_else(|| format!("stale or wrong Rapid reply from rank {rank}, operation {step}"))
}

// TODO(proof #1217): each block through the last readout is assigned exactly once, with no empty stage or gap.
pub fn coverage(count: usize, blocks: usize, ranges: &[(usize, usize)]) -> Result<(), String> {
    if !(1..=MAX_CARDS).contains(&count)
        || ranges.len() != count
        || ranges.first().map(|x| x.0) != Some(0)
        || ranges.last().map(|x| x.1) != Some(blocks)
        || ranges.iter().any(|(a, b)| a >= b)
        || ranges.windows(2).any(|w| w[0].1 != w[1].0)
    {
        return Err("incomplete or overlapping stage placement".into());
    }
    Ok(())
}

/// The committed bytes of every recurrent block, read through its current convolution side.
/// The engine flips that side once per wave, so its index depends on the tile size. The next
/// replay restores the index together with both sides.
// TODO(proof #1217): two replays compare equal exactly when every block's current contents do, whichever side holds them.
pub fn committed(
    sides: &[u32],
    blocks: usize,
    mut read: impl FnMut(usize, u32) -> Result<[Vec<u8>; 2], String>,
) -> Result<Vec<Vec<u8>>, String> {
    if sides.len() != blocks {
        return Err("wrong GDP cursor count".into());
    }
    let mut live = Vec::with_capacity(2 * blocks);
    for (i, &side) in sides.iter().enumerate() {
        live.extend(read(i, side)?);
    }
    Ok(live)
}

/// The program a round measures against, when it is not the engine default.
// TODO(proof #1217): a baseline is one plain program of the engine, with no replaced kernel, order or priority.
pub fn baseline(raw: &str) -> Result<Trial, String> {
    let mut lines = raw.lines();
    let (Some(line), None) = (lines.next(), lines.next()) else {
        return Err("a baseline is exactly one plan line".into());
    };
    let t = Trial::parse(line)?;
    if t.id != "control" {
        return Err(format!("a baseline must be named control, not {:?}", t.id));
    }
    if t.weights != Weights::default() || !t.kernels.is_empty() || t.orders.is_some() {
        return Err("a baseline takes no priority weights, kernels or orders".into());
    }
    Ok(t)
}

/// Refuse the plan column of a switch the engine no longer has.
// TODO(proof #1217): a plan flag without a matching engine switch never runs as if it had one.
fn known_switches(t: &Trial) -> Result<(), String> {
    if t.merge {
        return Err(format!(
            "{}: this engine has no merge of prefill programs. Remove merge",
            t.id
        ));
    }
    Ok(())
}

/// The writing and prompt orders of a program. The plan's time flag selects time order for both.
/// Without it the orders of the site stay, so a control can be the program serving runs. A site that
/// serves both in time order is named by the flag, which leaves the listed order for a plan without it.
// TODO(proof #1217): one of the two flag values always issues exactly the site's pair of orders.
pub fn issue_orders<T: PartialEq>(time: bool, site: T, listed: T, by_time: T) -> T {
    if time {
        by_time
    } else if site == by_time {
        listed
    } else {
        site
    }
}

/// What the engine resolved for the session before any candidate changed it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Resolved<T> {
    pub chain: bool,
    /// The writing order and the prompt order.
    pub orders: T,
}

/// The chain switch and the orders a program is built with. A named switch is absolute: `time` off
/// means the engine's listed order, whatever schedule the session has.
// TODO(proof #1217): a program that names nothing is built with exactly what the engine resolved.
pub fn program<T: PartialEq>(t: &Trial, engine: Resolved<T>, listed: T, by_time: T) -> Resolved<T> {
    let Some(open) = t.inherit else {
        return Resolved {
            chain: t.chain,
            orders: issue_orders(t.time, engine.orders, listed, by_time),
        };
    };
    Resolved {
        chain: if open.chain { engine.chain } else { t.chain },
        orders: match (open.time, t.time) {
            (true, _) => engine.orders,
            (false, true) => by_time,
            (false, false) => listed,
        },
    }
}

/// A control that leaves its program to the engine must also cut the prompt as the engine does.
// TODO(proof #1217): a control that names nothing runs the tile width the engine gives this prompt.
pub fn check_width(control: &Trial, engine: usize) -> Result<(), String> {
    if control.phase == Phase::Prefill && control.tile != engine.min(control.rows) {
        return Err(format!(
            "the engine reads this prompt in tiles of {engine} rows, this round's control uses {}. Name a width with --baseline '{{\"prefill\":{{\"tile\":{engine}}}}}'. Rapid measures up to {} rows",
            control.tile,
            plan::MAX_ROWS
        ));
    }
    Ok(())
}

/// The name of an engine option value in a settings line: `ChainPolishBurst` is
/// `chain-polish-burst`, as the engine's own switches spell it.
pub fn word(value: &impl std::fmt::Debug) -> String {
    let mut out = String::new();
    for c in format!("{value:?}").chars() {
        if c.is_ascii_uppercase() && out.ends_with(|p: char| p.is_ascii_alphanumeric()) {
            out.push('-');
        }
        if !c.is_whitespace() {
            out.push(c.to_ascii_lowercase());
        }
    }
    out
}

fn settings(line: &str) -> Result<BTreeMap<&str, &str>, String> {
    let mut found = BTreeMap::new();
    for item in line.split('\t') {
        let (key, value) = item
            .split_once('=')
            .filter(|(k, v)| {
                !k.is_empty()
                    && !v.is_empty()
                    && item.bytes().all(|c| c.is_ascii_graphic())
                    && k.bytes()
                        .all(|c| c.is_ascii_lowercase() || c.is_ascii_digit() || c == b'-')
            })
            .ok_or_else(|| format!("malformed engine setting {item:?}"))?;
        if found.insert(key, value).is_some() {
            return Err(format!("engine setting {key} appears twice"));
        }
    }
    Ok(found)
}

/// The settings in which two lines differ, each as the first and the second have it.
fn differences(a: &str, b: &str) -> Result<Vec<String>, String> {
    let (a, b) = (settings(a)?, settings(b)?);
    let keys: BTreeSet<_> = a.keys().chain(b.keys()).copied().collect();
    let show = |v: Option<&&str>| v.map_or("its default".to_owned(), |v| (*v).to_owned());
    Ok(keys
        .into_iter()
        .filter(|k| a.get(k) != b.get(k))
        .map(|k| format!("{k} is {} and {}", show(a.get(k)), show(b.get(k))))
        .collect())
}

/// The settings line of a group from the lines of its ranks.
// TODO(proof #1217): no round starts unless every rank resolved the same well-formed settings.
pub fn agreed(ranks: &[String]) -> Result<&str, String> {
    let first = ranks.first().ok_or("no worker reported its settings")?;
    settings(first)?;
    for (rank, line) in ranks.iter().enumerate().skip(1) {
        let wrong = differences(first, line)?;
        if !wrong.is_empty() || first != line {
            return Err(format!(
                "rank {rank} resolved other engine settings than rank 0: {}",
                wrong.join(", ")
            ));
        }
    }
    Ok(first)
}

/// Settings that change when a program is built, never which program.
const TIMING_ONLY: [&str; 1] = ["prewarm"];

/// Refuse orders made from graphs of a session with another engine program.
// TODO(proof #1217): a captured order is bound only under the settings its graphs were captured with.
pub fn check_capture(captured: &str, session: &str) -> Result<(), String> {
    let changes = differences(captured.trim_end_matches('\n'), session)?
        .into_iter()
        .filter(|d| !TIMING_ONLY.iter().any(|k| d.split(' ').next() == Some(k)))
        .collect::<Vec<_>>();
    if changes.is_empty() {
        return Ok(());
    }
    Err(format!(
        "orders from a capture with other engine settings (capture and session: {}). Capture the graphs again",
        changes.join(", ")
    ))
}

/// A round's control and candidates.
// TODO(proof #1217): the control runs the candidates' own workload and its depth fits the loaded cards.
pub fn batch(
    raw: &str,
    baseline: Option<Trial>,
    cards: usize,
) -> Result<(Trial, Vec<Trial>), String> {
    let Some(control) = baseline else {
        let trials = plan::batch(raw)?;
        trials.iter().try_for_each(known_switches)?;
        return Ok((trials[0].control(), trials));
    };
    let trials = plan::trials(raw)?;
    known_switches(&control)?;
    trials.iter().try_for_each(known_switches)?;
    if control.control() != trials[0].control() {
        return Err(
            "the baseline changes phase, prefix or rows of its round, or the form of its lines"
                .into(),
        );
    }
    let depth = control.depth(cards)?;
    for t in &trials {
        t.follows(&control, t.depth(cards)? == depth)?;
    }
    Ok((control, trials))
}

/// Seconds a round can still use. The queue stops allowing attempts this long before the
/// deadline the runner was given, which leaves time to drain.
// TODO(proof #1217): no projection counts on time in which the queue refuses to begin an attempt.
pub fn seconds_left(deadline: u64, now: u64) -> u64 {
    deadline.saturating_sub(90).saturating_sub(now)
}

pub fn slot(root: &Path, round: usize) -> PathBuf {
    root.join(format!("round-{round:03}"))
}

/// Close a round slot with a regular file. A directory cannot be renamed onto it, so a late
/// batch is refused at submission. False means a batch already holds the slot.
// TODO(proof #1217): a round slot is either closed or holds one submitted batch, never an accepted batch that no one reads.
pub fn retire(slot: &Path) -> Result<bool, String> {
    match std::fs::OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(slot)
    {
        Ok(_) => Ok(true),
        Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => Ok(!slot.is_dir()),
        Err(e) => Err(format!("cannot close {}: {e}", slot.display())),
    }
}

/// Close every slot from `round` on that holds no batch.
// TODO(proof #1217): once no further round is read, a batch submitted later is refused.
pub fn close_free(root: &Path, round: usize) -> Result<(), String> {
    (round..=MAX_ROUNDS).try_for_each(|n| retire(&slot(root, n)).map(drop))
}

/// What a session does with its rounds, apart from their order.
pub trait Rounds {
    type Batch;
    fn read(&mut self, n: usize) -> Result<Self::Batch, String>;
    /// False when the round's candidates do not fit the lease.
    fn run(&mut self, n: usize, batch: &Self::Batch) -> Result<bool, String>;
    /// Wait for a batch in slot `n`. A reason to stop means none was seen yet.
    fn idle(&mut self, n: usize) -> Result<Option<&'static str>, String>;
}

/// Run the planned rounds, then every batch that takes the next slot before it is closed.
/// Returns why no further round is read.
// TODO(proof #1217): a session ends well only after closing its next slot, so every batch that slot accepts is run unless the lease is too short.
pub fn session<R: Rounds>(
    r: &mut R,
    root: &Path,
    planned: Vec<R::Batch>,
) -> Result<&'static str, String> {
    let mut planned = planned.into_iter();
    for n in 1..=MAX_ROUNDS {
        let batch = match planned.next() {
            Some(batch) => batch,
            None => {
                let next = slot(root, n);
                if !next.is_dir() {
                    if let Some(why) = r.idle(n)? {
                        // A batch that took the slot first still runs.
                        if retire(&next)? {
                            return Ok(why);
                        }
                    }
                }
                r.read(n)?
            }
        };
        if !r.run(n, &batch)? {
            close_free(root, n + 1)?;
            return Ok("lease");
        }
    }
    Ok("done")
}

/// Why one replay fails the exactness check, if it does. The reference is none only for the
/// control pass that sets it.
// TODO(proof #1217): every sample passes only with a named token per row, finite scores and all reference tokens and score bits.
pub fn verdict(
    tokens: &[i32],
    scores: &[f32],
    reference: Option<&(Vec<i32>, Vec<u32>)>,
) -> Option<&'static str> {
    if scores.iter().any(|x| !x.is_finite()) {
        return Some("nonfinite");
    }
    if tokens.iter().any(|&t| t < 0) {
        return Some("wrong-token");
    }
    let (expected, bits) = reference?;
    if tokens != expected {
        Some("wrong-token")
    } else if scores.len() != bits.len() || scores.iter().zip(bits).any(|(x, b)| x.to_bits() != *b)
    {
        Some("wrong-logits")
    } else {
        None
    }
}

/// One duration per timed sample, or `-` without any.
pub fn durations(ns: &[u128]) -> String {
    if ns.is_empty() {
        return "-".into();
    }
    ns.iter().map(u128::to_string).collect::<Vec<_>>().join(",")
}

pub const MAX_REFERENCES: usize = 16;

struct Reference {
    workload: (Phase, usize, usize, Option<plan::Replay>),
    round: usize,
    tokens: Vec<i32>,
    bits: Vec<u32>,
}

/// The control output of every workload measured on this load.
#[derive(Default)]
pub struct References(Vec<Reference>);

impl References {
    // TODO(proof #1217): one workload has one control output for as long as the weights stay loaded.
    pub fn check(
        &mut self,
        round: usize,
        t: &Trial,
        tokens: &[i32],
        bits: &[u32],
    ) -> Result<(), String> {
        let workload = (t.phase, t.prefix, t.rows, t.replay);
        if let Some(r) = self.0.iter_mut().find(|r| r.workload == workload) {
            if r.tokens != tokens || r.bits != bits {
                return Err(format!(
                    "reference changed since round {}: an earlier candidate may have altered resident state. Discard every round after {0}",
                    r.round
                ));
            }
            r.round = round;
            return Ok(());
        }
        if self.0.len() >= MAX_REFERENCES {
            return Err("too many distinct workloads on one load. Start a new session".into());
        }
        self.0.push(Reference {
            workload,
            round,
            tokens: tokens.to_vec(),
            bits: bits.to_vec(),
        });
        Ok(())
    }
}

/// What a token replay needs from a loaded model, whatever runs it: one card or a group.
pub trait Stream {
    /// Before each block: a stop request, the queue's turn, and what the dashboard shows.
    fn turn(&mut self, block: usize, pos: usize, total: usize) -> Result<(), String>;
    /// Empty the lane. The next row read is position zero.
    fn start(&mut self) -> Result<(), String>;
    /// Read `ids` from `pos` as one stretch of a prompt that ends behind them. The engine cuts
    /// it into its own tiles, as serving does.
    fn read(&mut self, ids: &[i32], pos: usize) -> Result<(), String>;
    /// Generate: one decode step that takes `token` at `pos`.
    fn step(&mut self, token: i32, pos: usize) -> Result<(), String>;
    /// The engine's choice after the rows read or after that step.
    fn pick(&mut self) -> Result<i32, String>;
    /// Every score of the last row computed.
    fn scores(&mut self) -> Result<Vec<f32>, String>;
    /// A block is full.
    fn settled(&mut self) -> Result<(), String> {
        Ok(())
    }
    /// Keep the lane as it stands at `pos` under `slot`, for a window to start from.
    fn mark(&mut self, _slot: usize, _pos: usize) -> Result<(), String> {
        Err(NO_MARK.into())
    }
    /// Continue at `pos` from what `slot` keeps. The rows in front of it stay as the control
    /// wrote them: a window reads them and writes only its own.
    fn rewind(&mut self, _slot: usize, _pos: usize) -> Result<(), String> {
        Err(NO_MARK.into())
    }
    /// A stretch of blocks ends at `pos`.
    fn ended(&mut self, _pos: usize) -> Result<(), String> {
        Ok(())
    }
    /// A speed segment is done: positions replayed so far, of all this replay fills.
    fn reached(&mut self, _done: usize, _all: usize) {}
}

pub const NO_MARK: &str =
    "this model cannot return to a kept position yet, so it has no windows. Use --full";

/// Likeliest tokens the control keeps of every checked row of scores.
pub const NEAR: usize = 32;

/// What the control keeps of one row of scores. A candidate whose row is not bit-equal gets a
/// closeness figure from it.
#[derive(Clone, Debug, PartialEq)]
pub struct Near {
    /// The natural logarithm of the summed exponentials of the row.
    pub lse: f64,
    /// The likeliest tokens and their scores, best first.
    pub top: Vec<(u32, f32)>,
    /// The loss of the text's own next token, where the text goes on behind this row.
    pub loss: Option<f64>,
}

fn lse(scores: &[f32]) -> f64 {
    let max = f64::from(scores.iter().copied().fold(f32::NEG_INFINITY, f32::max));
    max + scores
        .iter()
        .map(|&x| (f64::from(x) - max).exp())
        .sum::<f64>()
        .ln()
}

fn top(scores: &[f32]) -> Vec<(u32, f32)> {
    let mut best: Vec<(u32, f32)> = Vec::with_capacity(NEAR + 1);
    for (i, &v) in scores.iter().enumerate() {
        if best.len() < NEAR || v > best[NEAR - 1].1 {
            let at = best.partition_point(|b| b.1 >= v);
            best.insert(at, (i as u32, v));
            best.truncate(NEAR);
        }
    }
    best
}

/// How far a row of scores is from the control's: the divergence of the control's distribution
/// from this one in nats, over the control's likeliest tokens with all others as one. It never
/// exceeds the divergence over every token.
// TODO(proof #1217): the figure is zero for an equal row, never negative, and never above the full divergence.
fn divergence(control: &Near, scores: &[f32], own: f64) -> Option<f64> {
    let (mut sum, mut p_in) = (0f64, 0f64);
    let mut ids = Vec::with_capacity(control.top.len());
    for &(id, score) in &control.top {
        let p = f64::from(score) - control.lse;
        let q = f64::from(*scores.get(id as usize)?) - own;
        sum += p.exp() * (p - q);
        p_in += p.exp();
        ids.push(id);
    }
    let p_out = 1. - p_in;
    if p_out > 1e-12 {
        // This row's mass on all other tokens, summed from the row itself. One minus the mass
        // on the likeliest ones loses it when this row is far more peaked than the control's,
        // and the figure would then exceed the full divergence.
        ids.sort_unstable();
        let q_out: f64 = scores
            .iter()
            .enumerate()
            .filter(|(i, _)| ids.binary_search(&(*i as u32)).is_err())
            .map(|(_, &x)| (f64::from(x) - own).exp())
            .sum();
        sum += p_out * (p_out.ln() - q_out.max(1e-300).ln());
    }
    Some(sum.max(0.))
}

/// What one replay gave: the engine's token at every checked position, a digest of every row of
/// scores read on the way, how close those rows are to the control's, and the time each part took.
#[derive(Default)]
pub struct Walk {
    /// The stretches of blocks replayed, in the order they ran.
    pub spans: Vec<(usize, usize)>,
    pub picks: Vec<i32>,
    pub marks: Vec<u64>,
    /// Of the control's own replay only.
    pub near: Vec<Near>,
    pub finite: bool,
    pub steps: usize,
    pub wide_ns: u128,
    pub step_ns: u128,
    pub read_ns: u128,
    /// Per speed segment: its first block, the block behind its last, its wide time, its
    /// generated tokens and their time.
    pub depths: Vec<(usize, usize, u128, usize, u128)>,
    /// Rows of scores that are not bit-equal to the control's, the sum of their divergence from
    /// the control's in nats, and the largest.
    pub differ: usize,
    pub apart: f64,
    pub furthest: f64,
    /// Checked rows behind which the text goes on, how often the engine's choice is the text's
    /// own token there, and the summed loss of that token: this replay's and the control's.
    pub places: usize,
    pub agree: usize,
    pub loss: f64,
    pub control_loss: f64,
}

impl Walk {
    /// Where the checks of `block` start in this replay.
    pub fn at(&self, replay: plan::Replay, block: usize) -> Option<usize> {
        let mut before = 0;
        for &(first, end) in &self.spans {
            if (first..end).contains(&block) {
                return Some((before + block - first) * replay.checks());
            }
            before += end - first;
        }
        None
    }

    pub fn blocks(&self) -> usize {
        self.spans.iter().map(|s| s.1 - s.0).sum()
    }

    fn note(
        &mut self,
        scores: &[f32],
        pick: i32,
        text: Option<i32>,
        control: Option<(&Walk, usize)>,
    ) -> Result<(), String> {
        let finite = !scores.is_empty() && scores.iter().all(|x| x.is_finite());
        self.finite &= finite;
        let mark = plan::fold(scores);
        self.picks.push(pick);
        self.marks.push(mark);
        let own = |scores: &[f32]| {
            let sum = lse(scores);
            let loss = text.and_then(|t| Some(sum - f64::from(*scores.get(usize::try_from(t).ok()?)?)));
            (sum, loss)
        };
        let (loss, base) = match control {
            None => {
                let (sum, loss) = if finite { own(scores) } else { (f64::NAN, None) };
                self.near.push(Near {
                    lse: sum,
                    top: top(scores),
                    loss,
                });
                (loss, loss)
            }
            Some((record, i)) => {
                let kept = record.near.get(i).ok_or("a replay left the control's record")?;
                if record.marks.get(i) == Some(&mark) {
                    (kept.loss, kept.loss)
                } else {
                    self.differ += 1;
                    if !finite {
                        (None, None)
                    } else {
                        let (sum, loss) = own(scores);
                        let far = divergence(kept, scores, sum)
                            .ok_or("a row of scores is narrower than the control's")?;
                        self.apart += far;
                        self.furthest = self.furthest.max(far);
                        (loss, kept.loss)
                    }
                }
            }
        };
        if let (Some(text), Some(loss), Some(base)) = (text, loss, base) {
            self.places += 1;
            self.agree += usize::from(text == pick);
            self.loss += loss;
            self.control_loss += base;
        }
        Ok(())
    }
}

/// Blocks between two visits to the queue inside one replay.
pub const GATE_BLOCKS: usize = 16;

/// Whether the queue gets a turn before this block of a long replay.
pub fn queue_turn(block: usize) -> bool {
    block != 0 && block.is_multiple_of(GATE_BLOCKS)
}

/// Which blocks one replay covers and where each stretch of them starts.
#[derive(Clone, Copy)]
pub struct Route<'a> {
    /// The stretches of blocks to replay, in the order to run them.
    pub spans: &'a [(usize, usize)],
    /// The windows of the round, in rising order. The control keeps the lane at the start of
    /// each, under the window's index, and a stretch that starts there continues from it.
    pub windows: &'a [(usize, usize)],
    /// The control's own replay of the whole context: it keeps those positions as it passes them.
    pub keep: bool,
    /// Block ends, besides the last of a stretch, where the lane shows what it leaves behind.
    /// The control's own replay names the ends of its later repeats, so each of them is
    /// compared with a state from before any candidate.
    pub ends: &'a [usize],
}

/// Replay the blocks of `route`. The stream supplies the rows read wide. The tokens generated
/// in a block come from the engine's own choices, or from `record` for a candidate: the
/// control's token is the candidate's own for as long as it is exact, so one wrong token does
/// not hide what comes after it. A stretch starts on an empty lane at position zero, or from
/// the position the control kept.
// TODO(proof #1217): a replay fills every position of its stretches exactly once, in rising order within a stretch, and reads the stream only at the positions it does not generate.
pub fn walk(
    s: &mut impl Stream,
    tokens: &[i32],
    replay: plan::Replay,
    route: Route,
    record: Option<&Walk>,
) -> Result<Walk, String> {
    let wide = replay.wide();
    let all: usize = route.spans.iter().map(|s| s.1.saturating_sub(s.0)).sum();
    let end = route.spans.iter().map(|s| s.1).max().unwrap_or(0);
    let total = replay.positions(end).ok_or("replay overflow")?;
    if tokens.len() < total {
        return Err("the stream is shorter than the replay".into());
    }
    if route.windows.len() > plan::MAX_MARKS
        || route.spans.iter().any(|s| s.0 >= s.1)
        || (route.keep && route.spans.first().map(|s| s.0) != Some(0))
        || (route.keep && route.spans.len() != 1)
    {
        return Err("invalid replay route".into());
    }
    let mut w = Walk {
        finite: true,
        spans: route.spans.to_vec(),
        ..Default::default()
    };
    let (mut segment, mut done) = ((0usize, 0u128, 0usize, 0u128), 0);
    for &(first, last) in route.spans {
        let slot = route.windows.iter().position(|w| w.0 == first);
        // The speed of a whole replay is reported by depth, that of a window as one figure.
        let ends = match slot {
            Some(_) if !route.keep => vec![last],
            _ => plan::ladder(last).into_iter().filter(|e| *e > first).collect(),
        };
        match slot {
            Some(slot) if !route.keep => s.rewind(slot, first * plan::BLOCK_ROWS)?,
            _ if first == 0 => s.start()?,
            _ => return Err("a replay can start only at position zero or where the control kept one".into()),
        }
        segment.0 = first;
        for block in first..last {
            let mut pos = block * plan::BLOCK_ROWS;
            if route.keep {
                if let Some(slot) = route.windows.iter().position(|w| w.0 == block) {
                    s.mark(slot, pos)?;
                }
            }
            s.turn(block, pos, total)?;
            let from = match record {
                Some(r) => Some((r, r.at(replay, block).ok_or("a replay left the control's record")?)),
                None => None,
            };
            let text = |k: usize| {
                let at = replay.predicted(block, k);
                (at % plan::BLOCK_ROWS < wide).then(|| tokens.get(at).copied()).flatten()
            };
            let begin = std::time::Instant::now();
            s.read(&tokens[pos..pos + wide], pos)?;
            segment.1 += begin.elapsed().as_nanos();
            pos += wide;
            let begin = std::time::Instant::now();
            let pick = s.pick()?;
            w.note(&s.scores()?, pick, text(0), from.map(|(r, i)| (r, i)))?;
            w.read_ns += begin.elapsed().as_nanos();
            for k in 0..replay.generate {
                let own = w.picks.len() - 1;
                let feed = match from {
                    Some((r, i)) => *r.picks.get(i + k).ok_or("a replay left the control's record")?,
                    None => w.picks[own],
                };
                if feed < 0 {
                    return Err("the engine chose no token to generate from".into());
                }
                let begin = std::time::Instant::now();
                s.step(feed, pos)?;
                segment.3 += begin.elapsed().as_nanos();
                segment.2 += 1;
                pos += 1;
                let begin = std::time::Instant::now();
                let pick = s.pick()?;
                w.note(&s.scores()?, pick, text(k + 1), from.map(|(r, i)| (r, i + k + 1)))?;
                w.read_ns += begin.elapsed().as_nanos();
            }
            s.settled()?;
            done += plan::BLOCK_ROWS;
            if ends.contains(&(block + 1)) {
                // A long replay shows where it is while it runs. The report uses the lines after it.
                s.reached(done, all * plan::BLOCK_ROWS);
                w.depths.push((segment.0, block + 1, segment.1, segment.2, segment.3));
                w.wide_ns += segment.1;
                w.steps += segment.2;
                w.step_ns += segment.3;
                segment = (block + 1, 0, 0, 0);
            }
            // What a stretch leaves behind is compared where it ends, so the control shows it there too.
            if block + 1 == last || route.ends.contains(&(block + 1)) {
                s.ended(pos)?;
            }
        }
    }
    Ok(w)
}

/// How a replay compares with the control's record: its status, the number of wrong picks and
/// the block and check of the first of them.
// TODO(proof #1217): a replay is exact only when every pick and every score digest equals the record's at the same place.
pub fn against(
    record: &Walk,
    got: &Walk,
    replay: plan::Replay,
) -> Result<(&'static str, usize, Option<(usize, usize)>), String> {
    let per = replay.checks();
    if got.picks.len() != got.blocks() * per || got.marks.len() != got.picks.len() {
        return Err("a replay checked other positions than its blocks have".into());
    }
    let (mut wrong, mut first, mut same) = (0, None, true);
    let mut own = 0;
    for &(a, b) in &got.spans {
        for block in a..b {
            let at = record
                .at(replay, block)
                .filter(|at| at + per <= record.picks.len() && at + per <= record.marks.len())
                .ok_or("a replay checked other positions than the control's")?;
            for k in 0..per {
                if record.picks[at + k] != got.picks[own + k] {
                    wrong += 1;
                    first = first.or(Some((block, k)));
                }
            }
            same &= record.marks[at..at + per] == got.marks[own..own + per];
            own += per;
        }
    }
    let status = if wrong != 0 {
        "wrong-tokens"
    } else if !same {
        "same-tokens"
    } else {
        "ok"
    };
    Ok((status, wrong, first))
}

/// The record a round keeps of the control's replay, as reference bits.
pub fn mark_bits(w: &Walk) -> Vec<u32> {
    w.marks
        .iter()
        .flat_map(|m| [*m as u32, (*m >> 32) as u32])
        .collect()
}

/// The control's record as a file: what another replay of the same stream, by any engine
/// build, can be held against. Little-endian: the name, a version, the blocks, the tokens
/// generated in each, the likeliest tokens kept per row and the number of rows. Then per row the
/// engine's choice, the digest of its scores, the logarithm of their summed exponentials, the
/// loss of the text's next token (not a number where the text does not go on), and the
/// likeliest tokens with their scores.
pub fn record_bytes(w: &Walk, replay: plan::Replay) -> Vec<u8> {
    let mut out = b"RAPIDREC".to_vec();
    for n in [1, w.blocks(), replay.generate, NEAR, w.picks.len()] {
        out.extend((n as u32).to_le_bytes());
    }
    out.extend(w.picks.iter().flat_map(|x| x.to_le_bytes()));
    out.extend(w.marks.iter().flat_map(|x| x.to_le_bytes()));
    out.extend(w.near.iter().flat_map(|x| (x.lse as f32).to_le_bytes()));
    out.extend(w.near.iter().flat_map(|x| (x.loss.unwrap_or(f64::NAN) as f32).to_le_bytes()));
    for row in &w.near {
        for i in 0..NEAR {
            let (id, score) = row.top.get(i).copied().unwrap_or((u32::MAX, f32::NAN));
            out.extend(id.to_le_bytes());
            out.extend(score.to_le_bytes());
        }
    }
    out
}

/// Upper bound on a serialized `RAPIDREC` file (covers 256 blocks at `MAX_GENERATE = 512`).
pub const MAX_RECORD_BYTES: usize = 64 << 20;
const MAX_RECORD_NEAR: usize = 256;
const RECORD_HEADER_BYTES: usize = 28;

/// A decoded `RAPIDREC` control replay record (`replay-NNN.record`).
#[derive(Clone, Debug, PartialEq)]
pub struct Record {
    pub blocks: usize,
    pub generate: usize,
    pub near: usize,
    pub picks: Vec<i32>,
    pub marks: Vec<u64>,
    pub rows: Vec<Near>,
    pub finite: bool,
}

impl Record {
    /// Raw little-endian `picks || marks` bytes hashed into the `RAPID\treplay` control digest.
    #[cfg(test)]
    pub fn digest_bytes(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(self.picks.len() * 12);
        out.extend(self.picks.iter().flat_map(|x| x.to_le_bytes()));
        out.extend(self.marks.iter().flat_map(|x| x.to_le_bytes()));
        out
    }
}

/// First checked position where two replay records disagree.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RecordMismatch {
    pub position: usize,
    pub block: usize,
    pub check: usize,
    pub control: i32,
    pub got: i32,
}

/// Cross-session / cross-build comparison between two `RAPIDREC` control records.
#[derive(Clone, Debug, PartialEq)]
pub struct RecordComparison {
    pub status: &'static str,
    pub checked: usize,
    pub wrong: usize,
    pub first: Option<RecordMismatch>,
    /// Mismatches on checks `0..generate` whose token is fed into the next generated step.
    pub fed_wrong: usize,
    pub first_fed: Option<RecordMismatch>,
    pub differ: usize,
    pub first_differ: Option<(usize, usize, usize)>,
    pub apart: f64,
    pub furthest: f64,
    pub places: usize,
    pub base_loss: f64,
    pub other_loss: f64,
}

/// Parse and validate a `RAPIDREC` v1 file written by [`record_bytes`].
// TODO(proof #1217): every accepted record has exact header and payload bounds, rising-rank finite top lists on finite rows, and round-trips `picks || marks` identically.
pub fn read_record(bytes: &[u8]) -> Result<Record, String> {
    if bytes.len() > MAX_RECORD_BYTES {
        return Err("Rapid replay record exceeds 64 MiB".into());
    }
    if bytes.len() < RECORD_HEADER_BYTES || &bytes[..8] != b"RAPIDREC" {
        return Err("not a Rapid replay record (missing RAPIDREC header)".into());
    }
    let u32_at = |off: usize| -> u32 {
        u32::from_le_bytes(bytes[off..off + 4].try_into().expect("4-byte slice"))
    };
    let version = u32_at(8);
    if version != 1 {
        return Err(format!("unsupported Rapid replay record version {version}"));
    }
    let blocks = u32_at(12) as usize;
    let generate = u32_at(16) as usize;
    let near = u32_at(20) as usize;
    let count = u32_at(24) as usize;
    let max_blocks = plan::MAX_CONTEXT / plan::BLOCK_ROWS;
    if !(1..=max_blocks).contains(&blocks)
        || generate > plan::MAX_GENERATE
        || !(1..=MAX_RECORD_NEAR).contains(&near)
    {
        return Err("Rapid replay record header out of bounds".into());
    }
    let checks = 1 + generate;
    if blocks.checked_mul(checks) != Some(count) {
        return Err("Rapid replay record row count does not match blocks * (1 + generate)".into());
    }
    let row_stride = 20usize
        .checked_add(8usize.checked_mul(near).ok_or("record stride overflow")?)
        .ok_or("record stride overflow")?;
    let expected = RECORD_HEADER_BYTES
        .checked_add(count.checked_mul(row_stride).ok_or("record size overflow")?)
        .ok_or("record size overflow")?;
    if bytes.len() != expected {
        return Err(format!(
            "Rapid replay record size mismatch: expected {expected} bytes, got {}",
            bytes.len()
        ));
    }

    let mut off = RECORD_HEADER_BYTES;
    let picks: Vec<i32> = bytes[off..off + 4 * count]
        .chunks_exact(4)
        .map(|c| i32::from_le_bytes(c.try_into().expect("i32")))
        .collect();
    off += 4 * count;

    let marks: Vec<u64> = bytes[off..off + 8 * count]
        .chunks_exact(8)
        .map(|c| u64::from_le_bytes(c.try_into().expect("u64")))
        .collect();
    off += 8 * count;

    let lses: Vec<f32> = bytes[off..off + 4 * count]
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes(c.try_into().expect("f32")))
        .collect();
    off += 4 * count;

    let mut losses = Vec::with_capacity(count);
    for c in bytes[off..off + 4 * count].chunks_exact(4) {
        let v = f32::from_le_bytes(c.try_into().expect("f32"));
        if v.is_nan() {
            losses.push(None);
        } else if v.is_finite() {
            losses.push(Some(f64::from(v)));
        } else {
            return Err("invalid infinite loss in Rapid replay record".into());
        }
    }
    off += 4 * count;

    let mut rows = Vec::with_capacity(count);
    let mut finite = true;
    for r in 0..count {
        let row_bytes = &bytes[off + r * near * 8..off + (r + 1) * near * 8];
        let mut row_finite = lses[r].is_finite();
        let mut padded = false;
        let mut seen = BTreeSet::new();
        let mut prev_score: Option<f32> = None;
        let mut top = Vec::with_capacity(near);
        for pair in row_bytes.chunks_exact(8) {
            let id = u32::from_le_bytes(pair[..4].try_into().expect("u32"));
            let score = f32::from_le_bytes(pair[4..].try_into().expect("f32"));
            if id == u32::MAX {
                if !score.is_nan() {
                    return Err("corrupt padding entry in Rapid replay record".into());
                }
                padded = true;
                continue;
            }
            if padded {
                return Err("entry after padding in Rapid replay record".into());
            }
            if !seen.insert(id) {
                return Err("duplicate token id in Rapid replay record top list".into());
            }
            if !score.is_finite() {
                row_finite = false;
            } else if row_finite {
                if let Some(prev) = prev_score {
                    if score > prev {
                        return Err("unsorted top scores in Rapid replay record".into());
                    }
                }
                prev_score = Some(score);
            }
            top.push((id, score));
        }
        if row_finite && (top.is_empty() || picks[r] < 0) {
            return Err("empty top list or negative token choice on finite Rapid replay row".into());
        }
        finite &= row_finite;
        rows.push(Near {
            lse: f64::from(lses[r]),
            top,
            loss: if row_finite { losses[r] } else { None },
        });
    }

    Ok(Record {
        blocks,
        generate,
        near,
        picks,
        marks,
        rows,
        finite,
    })
}

/// Non-negative Bregman KL lower bound `<= D_KL(base || other)` in nats from two recorded top-K rows.
// TODO(proof #1217): every summed Bregman term `p * ln(p / q) - p + q` is over disjoint vocabulary subsets and bounded by the true token probability, so the sum is non-negative and never exceeds full `D_KL(base || other)` (up to `f32` `lse` rounding).
pub fn record_row_divergence(
    base: &Near,
    base_cap: usize,
    other: &Near,
    other_cap: usize,
) -> Result<f64, String> {
    let base_map: BTreeMap<u32, f32> = base.top.iter().copied().collect();
    let other_map: BTreeMap<u32, f32> = other.top.iter().copied().collect();
    let base_exhaustive = base.top.len() < base_cap;
    let other_exhaustive = other.top.len() < other_cap;
    let q_tail_log = (!other_exhaustive)
        .then(|| other.top.last().map(|&(_, s)| f64::from(s) - other.lse))
        .flatten();
    let p_tail_log = (!base_exhaustive)
        .then(|| base.top.last().map(|&(_, s)| f64::from(s) - base.lse))
        .flatten();

    let bregman = |p: f64, lp: f64, q: f64, lq: f64| -> f64 { (p * (lp - lq) - p + q).max(0.0) };
    let mut sum = 0.0f64;

    for &(id, s_p) in &base.top {
        let lp = f64::from(s_p) - base.lse;
        let p = lp.exp();
        if let Some(&s_q) = other_map.get(&id) {
            let lq = f64::from(s_q) - other.lse;
            sum += bregman(p, lp, lq.exp(), lq);
        } else {
            let Some(lq_cap) = q_tail_log else {
                return Err("compared record has a narrower vocabulary than the reference record".into());
            };
            if lp > lq_cap {
                sum += bregman(p, lp, lq_cap.exp(), lq_cap);
            }
        }
    }

    for &(id, s_q) in &other.top {
        if base_map.contains_key(&id) {
            continue;
        }
        let Some(lp_cap) = p_tail_log else {
            return Err("replay records have different vocabulary sizes".into());
        };
        let lq = f64::from(s_q) - other.lse;
        if lq > lp_cap {
            sum += bregman(lp_cap.exp(), lp_cap, lq.exp(), lq);
        }
    }

    Ok(sum.max(0.0))
}

/// Compare `other` against `base` across every checked position of a replay.
// TODO(proof #1217): `status == "ok"` iff every pick and score digest matches across identical `(blocks, generate)` geometry on finite records.
pub fn compare_records(base: &Record, other: &Record) -> Result<RecordComparison, String> {
    if (base.blocks, base.generate) != (other.blocks, other.generate)
        || base.picks.len() != other.picks.len()
    {
        return Err(format!(
            "incompatible replay records: reference has {} blocks with generate={}, compared has {} blocks with generate={}",
            base.blocks, base.generate, other.blocks, other.generate
        ));
    }
    if !base.finite {
        return Err("reference replay record contains nonfinite scores".into());
    }
    let checked = base.picks.len();
    if !other.finite {
        return Ok(RecordComparison {
            status: "nonfinite",
            checked,
            wrong: 0,
            first: None,
            fed_wrong: 0,
            first_fed: None,
            differ: 0,
            first_differ: None,
            apart: 0.0,
            furthest: 0.0,
            places: 0,
            base_loss: 0.0,
            other_loss: 0.0,
        });
    }
    let replay = plan::Replay {
        generate: base.generate,
        window: 0,
    };
    let per = replay.checks();
    let mut wrong = 0usize;
    let mut first = None;
    let mut fed_wrong = 0usize;
    let mut first_fed = None;
    let mut differ = 0usize;
    let mut first_differ = None;
    let mut apart = 0.0f64;
    let mut furthest = 0.0f64;
    let mut places = 0usize;
    let mut base_loss = 0.0f64;
    let mut other_loss = 0.0f64;

    for block in 0..base.blocks {
        for k in 0..per {
            let idx = block * per + k;
            let pos = replay.predicted(block, k);
            if base.picks[idx] != other.picks[idx] {
                wrong += 1;
                let mismatch = RecordMismatch {
                    position: pos,
                    block,
                    check: k,
                    control: base.picks[idx],
                    got: other.picks[idx],
                };
                first = first.or(Some(mismatch));
                if k < base.generate {
                    fed_wrong += 1;
                    first_fed = first_fed.or(Some(mismatch));
                }
            }
            if base.marks[idx] != other.marks[idx] {
                differ += 1;
                first_differ = first_differ.or(Some((pos, block, k)));
                let far = record_row_divergence(
                    &base.rows[idx],
                    base.near,
                    &other.rows[idx],
                    other.near,
                )?;
                apart += far;
                furthest = furthest.max(far);
            }
            if let (Some(bl), Some(ol)) = (base.rows[idx].loss, other.rows[idx].loss) {
                places += 1;
                base_loss += bl;
                other_loss += ol;
            }
        }
    }

    let status = if wrong != 0 {
        "wrong-tokens"
    } else if differ != 0 {
        "same-tokens"
    } else {
        "ok"
    };

    Ok(RecordComparison {
        status,
        checked,
        wrong,
        first,
        fed_wrong,
        first_fed,
        differ,
        first_differ,
        apart,
        furthest,
        places,
        base_loss,
        other_loss,
    })
}

/// Format a `RAPID\trecord-compare` protocol line comparing two raw `RAPIDREC` byte slices.
pub fn compare_record_bytes(base: &[u8], other: &[u8]) -> Result<String, String> {
    let a = read_record(base)?;
    let b = read_record(other)?;
    let cmp = compare_records(&a, &b)?;
    let miss = cmp.first.map_or_else(
        || "-\t-\t-".to_string(),
        |m| format!("{}\t{}\t{}", m.position, m.control, m.got),
    );
    Ok(format!(
        "RAPID\trecord-compare\t{}\t{}\t{}\t{}\t{miss}\t{}\t{:.9}\t{:.9}\t{}\t{:.6}\t{:.6}",
        cmp.status,
        a.blocks,
        cmp.checked,
        cmp.wrong,
        cmp.differ,
        cmp.apart,
        cmp.furthest,
        cmp.places,
        cmp.other_loss,
        cmp.base_loss,
    ))
}

/// The stretches of blocks of a replay, as a line names them.
pub fn stretches(spans: &[(usize, usize)]) -> String {
    let all: Vec<_> = spans.iter().map(|(a, b)| format!("{a}-{b}")).collect();
    all.join(",")
}

/// The lines that report one replay: a `depth` line per speed segment, one `replay` line and
/// one `near` line. `found` is the count of wrong picks and the first of them, against `record`.
pub fn walk_lines(
    (n, id): (usize, &str),
    replay: plan::Replay,
    w: &Walk,
    record: Option<&Walk>,
    found: (usize, Option<(usize, usize)>),
    digest: impl Fn(&[u8]) -> String,
) -> Vec<String> {
    let mut lines: Vec<_> = w
        .depths
        .iter()
        .map(|(first, end, wide, steps, step)| {
            format!("depth\t{n}\t{id}\t{first}\t{end}\t{wide}\t{steps}\t{step}")
        })
        .collect();
    let (wrong, first) = found;
    let miss = match (first, record) {
        (Some((block, k)), Some(record)) => {
            let theirs = record.at(replay, block).and_then(|at| record.picks.get(at + k));
            let ours = w.at(replay, block).and_then(|at| w.picks.get(at + k));
            match (theirs, ours) {
                (Some(want), Some(got)) => format!("{}\t{want}\t{got}", replay.predicted(block, k)),
                _ => "-\t-\t-".into(),
            }
        }
        _ => "-\t-\t-".into(),
    };
    // The digest names the blocks in rising order, so two replays of the same blocks agree
    // whichever stretch ran first.
    let mut order = w.spans.clone();
    order.sort_unstable();
    let rows: Vec<_> = order
        .iter()
        .filter_map(|&(a, b)| Some((w.at(replay, a)?, (b - a) * replay.checks())))
        .collect();
    let mut all: Vec<u8> = Vec::new();
    for &(at, len) in &rows {
        all.extend(w.picks.get(at..at + len).unwrap_or(&[]).iter().flat_map(|x| x.to_le_bytes()));
    }
    for &(at, len) in &rows {
        all.extend(w.marks.get(at..at + len).unwrap_or(&[]).iter().flat_map(|x| x.to_le_bytes()));
    }
    let blocks = w.blocks();
    lines.push(format!(
        "replay\t{n}\t{id}\t{blocks}\t{}\t{}\t{wrong}\t{miss}\t{}\t{}\t{}\t{}\t{}\t{}\t{}",
        blocks * plan::BLOCK_ROWS,
        w.picks.len(),
        w.agree,
        w.places,
        w.wide_ns,
        w.steps,
        w.step_ns,
        w.read_ns,
        digest(&all)
    ));
    lines.push(format!(
        "near\t{n}\t{id}\t{}\t{:.9}\t{:.9}\t{:.6}\t{:.6}",
        w.differ, w.apart, w.furthest, w.loss, w.control_loss
    ));
    lines
}

/// What a graph node runs. Rapid reorders a graph only when all of it is vector and matrix work.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum Kind {
    Vector = 0,
    Matrix = 1,
    Reduction = 2,
    Transfer = 3,
    Train = 4,
    /// Raise or await an exchange with another card.
    Exchange = 5,
}

impl Kind {
    pub fn movable(self) -> bool {
        matches!(self, Self::Vector | Self::Matrix)
    }
}

/// One issued node: its index before Rapid's reordering, kind, operand size and predecessors.
pub type Issued<'a> = (usize, Kind, u64, &'a [usize]);

/// Append one graph in its final issue order to the program signature.
// TODO(proof #1217): every graph that reaches issue adds a self-delimiting record, so equal signatures mean equal graph sequences.
pub fn sign<'a>(out: &mut Vec<u8>, nodes: impl ExactSizeIterator<Item = Issued<'a>>) {
    out.extend_from_slice(&nodes.len().to_le_bytes());
    for (source, kind, bytes, after) in nodes {
        out.extend_from_slice(&source.to_le_bytes());
        out.push(kind as u8);
        out.extend_from_slice(&bytes.to_le_bytes());
        out.extend_from_slice(&after.len().to_le_bytes());
        for p in after {
            out.extend_from_slice(&p.to_le_bytes());
        }
    }
}

/// Match out-of-order completions without reusing a tile until all ranks acknowledged it.
pub struct Window {
    masks: Vec<u16>,
    all: u16,
    depth: usize,
    sent: usize,
    retired: usize,
}

impl Window {
    // TODO(proof #1217): only grant-sized, bounded windows with at least one real tile can issue.
    pub fn new(tiles: usize, cards: usize, depth: usize) -> Result<Self, String> {
        if !(1..=MAX_CARDS).contains(&cards)
            || !(1..=256).contains(&tiles)
            || !(1..=tiles.min(cards)).contains(&depth)
        {
            return Err("invalid prefill pipeline dimensions".into());
        }
        Ok(Self {
            masks: vec![0; tiles],
            all: (1 << cards) - 1,
            depth,
            sent: 0,
            retired: 0,
        })
    }
    pub fn done(&self) -> bool {
        self.retired == self.masks.len()
    }
    // TODO(proof #1217): issued but unretired tiles never exceed the selected depth.
    pub fn issue(&mut self) -> Option<usize> {
        if self.sent < self.masks.len() && self.sent - self.retired < self.depth {
            self.sent += 1;
            Some(self.sent - 1)
        } else {
            None
        }
    }
    // TODO(proof #1217): only distinct replies for outstanding work advance the fully acknowledged prefix.
    pub fn ack(&mut self, tile: usize, rank: usize) -> Result<(), String> {
        if tile < self.retired
            || tile >= self.sent
            || rank >= MAX_CARDS
            || (1 << rank) & self.all == 0
            || self.masks[tile] & (1 << rank) != 0
        {
            return Err(format!(
                "duplicate or unexpected receipt for tile {tile} on rank {rank}"
            ));
        }
        self.masks[tile] |= 1 << rank;
        while self.masks.get(self.retired) == Some(&self.all) {
            self.retired += 1;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::super::plan;
    use super::*;

    /// A lane whose choice after a row depends on every token before it. `wrong` is the position
    /// whose token it gets wrong, `blurred` the position whose scores it gets slightly off.
    #[derive(Default)]
    struct Toy {
        state: u64,
        pos: usize,
        last: i32,
        off: bool,
        wrong: Option<usize>,
        blurred: Option<usize>,
        kept: Vec<Option<(u64, usize)>>,
        turns: Vec<usize>,
        reached: Vec<(usize, usize)>,
        ended: Vec<usize>,
    }

    impl Toy {
        fn eat(&mut self, id: i32) {
            self.state = self.state.wrapping_mul(31).wrapping_add(id as u64 + 1);
            self.pos += 1;
            self.last = (self.state % 50) as i32 + i32::from(self.wrong == Some(self.pos));
            self.off = self.blurred == Some(self.pos);
        }
    }

    impl Stream for Toy {
        fn turn(&mut self, block: usize, pos: usize, _total: usize) -> Result<(), String> {
            assert_eq!((pos, self.pos), (block * plan::BLOCK_ROWS, pos));
            self.turns.push(block);
            Ok(())
        }
        fn start(&mut self) -> Result<(), String> {
            (self.state, self.pos) = (0, 0);
            Ok(())
        }
        fn read(&mut self, ids: &[i32], pos: usize) -> Result<(), String> {
            assert_eq!(pos, self.pos);
            ids.iter().for_each(|&id| self.eat(id));
            Ok(())
        }
        fn step(&mut self, token: i32, pos: usize) -> Result<(), String> {
            assert_eq!(pos, self.pos);
            self.eat(token);
            Ok(())
        }
        fn pick(&mut self) -> Result<i32, String> {
            Ok(self.last)
        }
        // Fifty scores whose largest is the choice.
        fn scores(&mut self) -> Result<Vec<f32>, String> {
            let mut row: Vec<f32> = (0..50).map(|i| ((self.state >> (i % 13)) % 7) as f32 * 0.25).collect();
            row[self.last.min(49) as usize] = 4. + if self.off { 0.125 } else { 0. };
            Ok(row)
        }
        fn mark(&mut self, slot: usize, pos: usize) -> Result<(), String> {
            assert_eq!(pos, self.pos);
            self.kept.resize(self.kept.len().max(slot + 1), None);
            self.kept[slot] = Some((self.state, pos));
            Ok(())
        }
        fn rewind(&mut self, slot: usize, pos: usize) -> Result<(), String> {
            (self.state, self.pos) = self.kept[slot].ok_or("nothing kept")?;
            assert_eq!(pos, self.pos);
            Ok(())
        }
        fn ended(&mut self, pos: usize) -> Result<(), String> {
            self.ended.push(pos);
            Ok(())
        }
        fn reached(&mut self, done: usize, all: usize) {
            self.reached.push((done, all));
        }
    }

    #[test]
    fn a_replay_fills_every_position_once_and_feeds_a_candidate_the_record() {
        const B: usize = plan::BLOCK_ROWS;
        let tokens: Vec<i32> = (0..10 * B as i32).map(|i| i * 7 % 50).collect();
        let replay = plan::Replay { generate: 3, window: 0 };
        let whole = [(0, 9)];
        let route = Route { spans: &whole, windows: &[], keep: false, ends: &[] };
        let mut control = Toy::default();
        let record = walk(&mut control, &tokens, replay, route, None).unwrap();
        // Nine blocks: 4,093 rows read and 3 tokens generated in each.
        assert_eq!((control.pos, control.turns.len()), (9 * B, 9));
        assert_eq!(control.reached, [(2 * B, 9 * B), (8 * B, 9 * B), (9 * B, 9 * B)]);
        assert_eq!(control.ended, [9 * B]);
        assert_eq!((record.picks.len(), record.marks.len(), record.near.len()), (36, 36, 36));
        assert_eq!((record.steps, record.finite, record.blocks()), (27, true, 9));
        assert_eq!(record.depths.iter().map(|d| (d.0, d.1, d.3)).collect::<Vec<_>>(), [(0, 2, 6), (2, 8, 18), (8, 9, 3)]);
        // The text goes on behind the last check of every block: one place each.
        assert_eq!((record.places, record.differ), (9, 0));
        assert!(record.loss > 0. && record.loss == record.control_loss);
        assert_eq!((record.at(replay, 0), record.at(replay, 8), record.at(replay, 9)), (Some(0), Some(32), None));
        // The same program again is exact, and so is a shorter repeat of it.
        let mut same = Toy::default();
        let again = walk(&mut same, &tokens, replay, route, Some(&record)).unwrap();
        assert_eq!(against(&record, &again, replay), Ok(("ok", 0, None)));
        assert_eq!((again.differ, again.apart, again.loss), (0, 0., record.loss));
        let first = Route { spans: &[(0, 2)], ..route };
        let short = walk(&mut same, &tokens, replay, first, Some(&record)).unwrap();
        assert_eq!(against(&record, &short, replay), Ok(("ok", 0, None)));
        // One wrong generated token is one finding: the candidate goes on from the control's token.
        let at = 3 * B + B - 1;
        let mut bad = Toy {
            wrong: Some(at),
            ..Default::default()
        };
        let got = walk(&mut bad, &tokens, replay, route, Some(&record)).unwrap();
        let (status, count, first) = against(&record, &got, replay).unwrap();
        assert_eq!((status, count, first), ("wrong-tokens", 1, Some((3, 2))));
        assert_eq!(replay.predicted(3, 2), at);
        let lines = walk_lines((2, "bad"), replay, &got, Some(&record), (count, first), |_| "d".into());
        assert_eq!(lines.len(), 5);
        assert!(lines[0].starts_with("depth\t2\tbad\t0\t2\t"));
        let fields: Vec<_> = lines[3].split('\t').collect();
        assert_eq!(fields.len(), 17);
        assert_eq!(fields[..7], ["replay", "2", "bad", "9", "36864", "36", "1"]);
        assert_eq!(fields[7], at.to_string());
        assert!(lines[4].starts_with("near\t2\tbad\t1\t"));
        // Scores that are slightly off with the same token are not exact, and the figure says how far.
        let mut blur = Toy {
            blurred: Some(at),
            ..Default::default()
        };
        let near = walk(&mut blur, &tokens, replay, route, Some(&record)).unwrap();
        assert_eq!(against(&record, &near, replay).unwrap(), ("same-tokens", 0, None));
        assert_eq!(near.differ, 1);
        assert!(near.apart > 0. && near.apart < 0.01 && near.furthest == near.apart);
        // Without a record the walk follows its own choices, so a wrong token changes what follows.
        let mut alone = Toy {
            wrong: Some(at),
            ..Default::default()
        };
        let drift = walk(&mut alone, &tokens, replay, route, None).unwrap();
        assert!(against(&record, &drift, replay).unwrap().1 > 1);
        // A stream shorter than the replay is refused before anything runs.
        let mut none = Toy::default();
        assert!(walk(&mut none, &tokens[..9 * B - 1], replay, route, None).is_err());
        assert!(none.turns.is_empty());
        assert!(queue_turn(16) && queue_turn(32) && !queue_turn(0) && !queue_turn(17));
        // The record as a file: a header of 28 bytes, then 20 bytes and the likeliest tokens per row.
        assert_eq!(record_bytes(&record, replay).len(), 28 + 36 * (20 + NEAR * 8));
        assert_eq!(mark_bits(&record).len(), 72);
        assert_eq!(stretches(&[(0, 3), (7, 9)]), "0-3,7-9");
    }

    #[test]
    fn a_window_starts_from_what_the_control_kept_and_sees_only_its_own_blocks() {
        const B: usize = plan::BLOCK_ROWS;
        let tokens: Vec<i32> = (0..20 * B as i32).map(|i| i * 11 % 50).collect();
        let replay = plan::Replay { generate: 2, window: 2 };
        let windows = replay.windows(20);
        assert_eq!(windows, [(0, 3), (7, 9), (15, 17), (18, 20)]);
        let whole = [(0, 20)];
        let mut lane = Toy::default();
        let ends: Vec<usize> = windows.iter().map(|w| w.1).collect();
        let fill = Route { spans: &whole, windows: &windows, keep: true, ends: &ends };
        let record = walk(&mut lane, &tokens, replay, fill, None).unwrap();
        assert_eq!(lane.kept.iter().map(|k| k.unwrap().1).collect::<Vec<_>>(), [0, 7 * B, 15 * B, 18 * B]);
        // The control repeats the windows, shallowest first, with its own answers.
        let again = walk(&mut lane, &tokens, replay, Route { spans: &windows, windows: &windows, keep: false, ends: &[] }, Some(&record)).unwrap();
        assert_eq!(against(&record, &again, replay), Ok(("ok", 0, None)));
        assert_eq!((again.blocks(), again.picks.len()), (9, 27));
        assert_eq!(again.depths.iter().map(|d| (d.0, d.1)).collect::<Vec<_>>(), windows);
        // The control showed what it leaves behind at the end of every window, in the fill and in the repeat.
        assert_eq!(lane.ended, [3 * B, 9 * B, 17 * B, 20 * B, 3 * B, 9 * B, 17 * B, 20 * B]);
        // A candidate replays them deepest first. A wrong token inside a window is found.
        let deep: Vec<_> = windows.iter().rev().copied().collect();
        let route = Route { spans: &deep, windows: &windows, keep: false, ends: &[] };
        lane.wrong = Some(15 * B + B - 1);
        let got = walk(&mut lane, &tokens, replay, route, Some(&record)).unwrap();
        assert_eq!(against(&record, &got, replay).unwrap(), ("wrong-tokens", 1, Some((15, 1))));
        assert_eq!(got.at(replay, 18), Some(0));
        // One outside every window is not: a window checks only its own blocks.
        lane.wrong = Some(12 * B);
        let blind = walk(&mut lane, &tokens, replay, route, Some(&record)).unwrap();
        assert_eq!(against(&record, &blind, replay), Ok(("ok", 0, None)));
        // An exact replay of the windows and the control's repeat name one digest, whichever stretch ran first.
        let name = |w: &Walk| {
            let lines = walk_lines((1, "x"), replay, w, Some(&record), (0, None), |b| format!("{b:?}"));
            let line = lines.iter().find(|l| l.starts_with("replay\t")).unwrap();
            line.rsplit('\t').next().unwrap().to_string()
        };
        assert_eq!(name(&blind), name(&again));
        assert_ne!(name(&got), name(&again));
        // A stretch that starts where nothing was kept is refused, and so is a model without kept positions.
        let stray = Route { spans: &[(4, 6)], windows: &windows, keep: false, ends: &[] };
        assert!(walk(&mut lane, &tokens, replay, stray, Some(&record)).is_err());
        struct Plain(Toy);
        impl Stream for Plain {
            fn turn(&mut self, b: usize, p: usize, t: usize) -> Result<(), String> {
                self.0.turn(b, p, t)
            }
            fn start(&mut self) -> Result<(), String> {
                self.0.start()
            }
            fn read(&mut self, ids: &[i32], pos: usize) -> Result<(), String> {
                self.0.read(ids, pos)
            }
            fn step(&mut self, token: i32, pos: usize) -> Result<(), String> {
                self.0.step(token, pos)
            }
            fn pick(&mut self) -> Result<i32, String> {
                self.0.pick()
            }
            fn scores(&mut self) -> Result<Vec<f32>, String> {
                self.0.scores()
            }
        }
        let refused = walk(&mut Plain(Toy::default()), &tokens, replay, fill, None).map(drop);
        assert_eq!(refused, Err(NO_MARK.into()));
    }

    #[test]
    fn the_closeness_figure_is_zero_for_an_equal_row_and_grows_with_the_distance() {
        let row: Vec<f32> = (0..100).map(|i| (i % 17) as f32 * 0.5).collect();
        let kept = Near {
            lse: lse(&row),
            top: top(&row),
            loss: None,
        };
        assert_eq!(kept.top.len(), NEAR);
        assert_eq!(kept.top[0], (16, 8.0));
        assert!(kept.top.windows(2).all(|w| w[0].1 >= w[1].1));
        assert!(divergence(&kept, &row, kept.lse).unwrap().abs() < 1e-12);
        // A constant added to every score is the same distribution.
        let shifted: Vec<f32> = row.iter().map(|x| x + 3.).collect();
        assert!(divergence(&kept, &shifted, lse(&shifted)).unwrap() < 1e-6);
        let mut near = row.clone();
        near[16] += 0.01;
        let mut far = row.clone();
        far[16] -= 4.;
        let (a, b) = (
            divergence(&kept, &near, lse(&near)).unwrap(),
            divergence(&kept, &far, lse(&far)).unwrap(),
        );
        assert!(a > 0. && a < 1e-4 && b > 0.1, "{a} {b}");
        assert_eq!(divergence(&kept, &row[..10], 0.), None);
        // A row far more peaked than the control's has almost no mass outside the control's
        // likeliest tokens. The figure still stays below the divergence over every token.
        let mut sharp = row.clone();
        for (i, x) in sharp.iter_mut().enumerate() {
            if kept.top.iter().all(|t| t.0 as usize != i) {
                *x -= 60.;
            }
        }
        let own = lse(&sharp);
        let full: f64 = row
            .iter()
            .zip(&sharp)
            .map(|(&p, &q)| {
                let (p, q) = (f64::from(p) - kept.lse, f64::from(q) - own);
                p.exp() * (p - q)
            })
            .sum();
        let bound = divergence(&kept, &sharp, own).unwrap();
        assert!(bound > 1. && bound <= full + 1e-9, "{bound} {full}");
        // The summed probability is one.
        let p: f64 = row.iter().map(|&x| (f64::from(x) - kept.lse).exp()).sum();
        assert!((p - 1.).abs() < 1e-9);
    }

    /// A two-sided convolution buffer of one block that flips once per wave of up to 256 rows.
    fn replay(rows: usize, tile: usize) -> ([Vec<u8>; 2], u32) {
        let mut sides = [vec![7; 4], vec![9; 4]];
        let mut side = 0;
        let mut pos = 0usize;
        for _ in 0..rows / tile {
            let end = pos + tile;
            while pos < end {
                pos += (end - pos).min(256);
                side ^= 1;
                sides[side] = (pos as u32).to_le_bytes().to_vec();
            }
        }
        (sides, side as u32)
    }

    #[test]
    fn the_same_state_on_another_side_is_not_wrong() {
        let live = |(sides, side): &([Vec<u8>; 2], u32)| {
            committed(&[*side], 1, |_, s| {
                Ok([vec![1, 2, 3], sides[s as usize].clone()])
            })
            .unwrap()
        };
        for (rows, tile) in [(256, 128), (128, 64), (128, 32), (768, 384), (768, 128)] {
            let control = replay(rows, rows);
            let mut candidate = replay(rows, tile);
            assert_ne!(control.1, candidate.1, "{rows} by {tile}");
            assert_eq!(live(&control), live(&candidate), "{rows} by {tile}");
            // The side left behind is scratch. The current one is state.
            candidate.0[1 - candidate.1 as usize][0] ^= 1;
            assert_eq!(live(&control), live(&candidate));
            candidate.0[candidate.1 as usize][0] ^= 1;
            assert_ne!(live(&control), live(&candidate));
        }
        assert_eq!(replay(1024, 1024).1, replay(1024, 32).1);
        assert!(committed(&[0], 2, |_, _| Ok([vec![], vec![]])).is_err());
        assert!(committed(&[4], 1, |_, _| Err("no such side".into())).is_err());
    }

    #[test]
    fn a_round_slot_is_closed_or_submitted_but_never_both() {
        let root = std::env::temp_dir().join(format!("rapid-slot-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        let batch = root.join("incoming");
        std::fs::create_dir_all(&batch).unwrap();
        std::fs::write(batch.join("plan"), "x").unwrap();
        let slot = root.join("round-002");
        assert_eq!(retire(&slot), Ok(true));
        assert!(slot.is_file());
        assert!(std::fs::rename(&batch, &slot).is_err());
        assert!(batch.join("plan").is_file() && !slot.join("plan").exists());
        assert_eq!(retire(&slot), Ok(true));
        let early = root.join("round-003");
        std::fs::rename(&batch, &early).unwrap();
        assert_eq!(retire(&early), Ok(false));
        assert!(early.join("plan").is_file());
        assert!(retire(&root.join("missing/round-004")).is_err());
        std::fs::remove_dir_all(&root).unwrap();
    }

    const PLAIN: &str = "control\tprefill\t0\t2048\t1024\t0\t0\t0\t0,0,0,0,0,0\t-\t-\t-";
    const CHAINED: &str = "control\tprefill\t0\t2048\t512\t1\t0\t1\t0,0,0,0,0,0\t-\t-\t-\t2";

    #[test]
    fn a_switch_the_engine_lost_is_refused_in_control_and_candidate() {
        let candidate = PLAIN.replace("control", "one");
        let merged = candidate.replace("1024\t0\t0\t0", "1024\t0\t1\t0");
        assert_ne!(candidate, merged);
        assert!(batch(&candidate, None, 1).is_ok());
        assert!(batch(&merged, None, 1).unwrap_err().contains("merge"));
        let base = |line: &str| Some(baseline(line).unwrap());
        assert!(batch(&candidate, base(CHAINED), 2).is_ok());
        assert!(batch(&merged, base(CHAINED), 2).is_err());
        let control = CHAINED.replace("512\t1\t0", "512\t1\t1");
        assert!(batch(&candidate, base(&control), 2)
            .unwrap_err()
            .contains("control"));
    }

    #[test]
    fn one_time_flag_always_names_the_orders_of_the_site() {
        // (writing, prompt), each listed, by time or by a schedule.
        for writing in 0..3 {
            for prompt in 0..3 {
                let site = (writing, prompt);
                let issued = |time| issue_orders(time, site, (0, 0), (1, 1));
                assert_eq!(issued(true), (1, 1));
                assert!(issued(false) == site || issued(true) == site, "{site:?}");
                assert_ne!(issued(false), issued(true), "{site:?}");
            }
        }
    }

    /// The engine's settings as (writing order, prompt order): listed 0, by time 1, a schedule 2.
    const LISTED: (u8, u8) = (0, 0);
    const TIME: (u8, u8) = (1, 1);

    fn sites() -> impl Iterator<Item = Resolved<(u8, u8)>> {
        (0..18).map(|i| Resolved {
            chain: i % 2 == 1,
            orders: (i / 2 % 3, i / 6),
        })
    }

    #[test]
    fn the_control_is_the_engine_program_and_candidates_change_what_they_name() {
        let line = |flags: &str| {
            PLAIN
                .replace("control", "a")
                .replace("1024\t0\t0\t0", &format!("1024\t{flags}"))
        };
        for engine in sites() {
            let run = |flags: &str| {
                let (control, trials) = batch(&line(flags), None, 1).unwrap();
                [&control, &trials[0]].map(|t| program(t, engine, LISTED, TIME))
            };
            let [control, same] = run("-\t-\t-");
            assert_eq!((control, same), (engine, engine));
            // Exactly one of the two chain candidates is the control's own program.
            let ([_, on], [_, off]) = (run("1\t-\t-"), run("0\t-\t-"));
            assert!((on == engine) != (off == engine), "{engine:?}");
            assert_eq!((on.orders, off.orders), (engine.orders, engine.orders));
            let ([_, time], [_, listed]) = (run("-\t-\t1"), run("-\t-\t0"));
            assert_eq!((time.chain, time.orders), (engine.chain, TIME));
            assert_eq!((listed.chain, listed.orders), (engine.chain, LISTED));
            // The older form keeps its control without chaining.
            let [control, chained] = run("1\t0\t0");
            assert!(!control.chain && chained.chain);
            assert_eq!(
                control.orders,
                issue_orders(false, engine.orders, LISTED, TIME)
            );
        }
    }

    #[test]
    fn a_baseline_names_part_of_the_program_and_leaves_the_rest() {
        let own = CHAINED.replace("1\t0\t1", "1\t-\t-");
        let control = baseline(&own).unwrap();
        for engine in sites() {
            let p = program(&control, engine, LISTED, TIME);
            assert_eq!((p.chain, p.orders), (true, engine.orders));
        }
        let open = own.replace("control", "a");
        assert!(batch(&open, Some(control.clone()), 2).is_ok());
        let old = PLAIN.replace("control", "a");
        let e = batch(&old, Some(control), 2).unwrap_err();
        assert!(e.contains("form"), "{e}");
    }

    #[test]
    fn the_control_reads_the_prompt_as_wide_as_the_engine() {
        let control = |rows: usize| {
            let line = format!("a\tprefill\t0\t{rows}\t32\t-\t-\t-\t0,0,0,0,0,0\t-\t-");
            batch(&line, None, 4).unwrap().0
        };
        for (rows, engine, fits) in [
            (4096, 1024, true),
            (512, 1024, true),
            (512, 4096, true),
            (4096, 512, false),
            (4096, 2048, false),
            (1024, 512, false),
        ] {
            assert_eq!(
                check_width(&control(rows), engine).is_ok(),
                fits,
                "{rows} {engine}"
            );
        }
        let decode = "a\tdecode\t64\t1\t1\t-\t-\t-\t0,0,0,0,0,0\t-\t-";
        assert!(check_width(&batch(decode, None, 1).unwrap().0, 4096).is_ok());
    }

    #[test]
    fn option_names_match_the_spelling_of_the_engine_switches() {
        #[allow(dead_code)] // (only its Debug output counts)
        #[derive(Debug)]
        enum Name {
            Default,
            PolishV2Gentle,
            Bf16Burst,
            Hoisted(Option<u8>),
        }
        assert_eq!(word(&Name::Default), "default");
        assert_eq!(word(&Name::PolishV2Gentle), "polish-v2-gentle");
        assert_eq!(word(&Name::Bf16Burst), "bf16-burst");
        assert_eq!(word(&Name::Hoisted(Some(3))), "hoisted(some(3))");
    }

    #[test]
    fn every_rank_resolved_the_same_settings_or_no_round_starts() {
        let line = "fp8=1\tchain=1\tschedule=chain-polish-burst\tprewarm=1".to_owned();
        for cards in 1..=MAX_CARDS {
            let mut ranks = vec![line.clone(); cards];
            assert_eq!(agreed(&ranks), Ok(line.as_str()));
            if cards > 1 {
                ranks[cards - 1] = line.replace("chain=1", "chain=0");
                let e = agreed(&ranks).unwrap_err();
                assert!(e.contains(&format!("rank {}", cards - 1)), "{e}");
                assert!(e.contains("chain is 1 and 0"), "{e}");
                ranks[cards - 1] = format!("{line}\tmoe-sram=1");
                let e = agreed(&ranks).unwrap_err();
                assert!(e.contains("moe-sram is its default and 1"), "{e}");
                ranks[cards - 1] = "chain=1\tfp8=1\tschedule=chain-polish-burst\tprewarm=1".into();
                assert!(agreed(&ranks).is_err());
            }
        }
        assert!(agreed(&[]).is_err());
        for bad in [
            "", "chain", "=1", "chain=", "a=1\ta=1", "a=1\t", "a b=1", "a=1 2", "A=1",
        ] {
            assert!(agreed(&[bad.to_owned()]).is_err(), "{bad:?}");
        }
    }

    #[test]
    fn an_order_needs_the_settings_of_its_capture() {
        let session = "chain=1\tschedule=default\tprewarm=1";
        assert!(check_capture(session, session).is_ok());
        assert!(check_capture(&format!("{session}\n"), session).is_ok());
        assert!(check_capture(&session.replace("prewarm=1", "prewarm=0"), session).is_ok());
        for other in ["chain=0", "chain=1\tmoe-sram=1"] {
            let e = check_capture(&session.replace("chain=1", other), session).unwrap_err();
            assert!(e.contains("Capture the graphs again"), "{e}");
        }
        assert!(check_capture("", session).is_err());
    }

    #[test]
    fn a_baseline_is_one_plain_line_named_control() {
        let t = baseline(CHAINED).unwrap();
        assert_eq!((t.tile, t.pipeline), (512, Some(2)));
        assert!(t.chain && !t.merge && t.time);
        assert_eq!(baseline(&format!("{CHAINED}\n")), Ok(t));
        let time = "control\tdecode\t64\t1\t1\t0\t0\t1\t0,0,0,0,0,0\t-\t-\t-";
        assert!(baseline(time).unwrap().time);
        let pin = "0a".repeat(48);
        for bad in [
            String::new(),
            "\n".into(),
            format!("{CHAINED}\n{CHAINED}"),
            format!("{CHAINED}\n\n"),
            CHAINED.replace("control", "other"),
            CHAINED.replace("0,0,0,0,0,0", "0,0,1,0,0,0"),
            CHAINED.replacen("-\t-", &format!("a.o\t{pin}"), 1),
            PLAIN.replace("-\t-\t-", &format!("-\t-\t{pin}")),
            CHAINED.replace("2048\t512", "2048\t768"),
            CHAINED.replace("\t2", "\t9"),
            time.replace("decode\t64\t1\t1\t0", "decode\t64\t1\t1\t1"),
        ] {
            assert!(baseline(&bad).is_err(), "{bad:?}");
        }
    }

    #[test]
    fn a_round_measures_against_its_own_control() {
        let named = |line: &str, id: &str| line.replace("control", id);
        let with = |line: &str, raw: &str, cards| batch(raw, Some(baseline(line).unwrap()), cards);
        // A plain candidate is a real one against a chained control.
        let raw = format!("{}\n{}", named(PLAIN, "plain"), named(CHAINED, "same"));
        let (control, trials) = with(CHAINED, &raw, 4).unwrap();
        assert_eq!(control, baseline(CHAINED).unwrap());
        assert_eq!(trials.len(), 2);
        assert_eq!(batch(&raw, None, 4).unwrap().0, trials[0].control());
        // Another workload, a depth beyond the cards and the reserved name.
        for other in ["32\t2048", "0\t4096"] {
            let raw = named(CHAINED, "a").replacen("0\t2048", other, 1);
            let e = with(CHAINED, &raw, 4).unwrap_err();
            assert!(e.contains("phase, prefix or rows"), "{e}");
        }
        assert!(with(CHAINED, &named(PLAIN, "a"), 1).is_err());
        assert!(with(CHAINED, CHAINED, 4).unwrap_err().contains("reserved"));
    }

    #[test]
    fn captured_orders_need_the_control_of_their_round() {
        let pin = "0a".repeat(48);
        let ordered = |line: &str| {
            line.replace("control", "a")
                .replace("-\t-\t-", &format!("-\t-\t{pin}"))
        };
        let check = |raw: &str, base: Option<&str>, cards| {
            batch(raw, base.map(|b| baseline(b).unwrap()), cards)
        };
        assert!(check(&ordered(PLAIN), None, 4).is_ok());
        assert!(check(&ordered(CHAINED), None, 4).is_err());
        assert!(check(&ordered(CHAINED), Some(CHAINED), 4).is_ok());
        assert!(check(&ordered(PLAIN), Some(CHAINED), 4).is_err());
        for (from, to) in [
            ("512\t1\t0\t1", "512\t0\t0\t1"),
            ("512\t1\t0\t1", "512\t1\t0\t0"),
            ("512\t1", "1024\t1"),
            ("\t2", "\t3"),
        ] {
            let mut raw = ordered(CHAINED);
            let at = raw.rfind(from).unwrap();
            raw.replace_range(at..at + from.len(), to);
            let e = check(&raw, Some(CHAINED), 4).unwrap_err();
            assert!(e.contains("this round's control"), "{to:?}: {e}");
        }
        // Leaving the depth out means the most the cards allow.
        let open = ordered(CHAINED).replace(&format!("{pin}\t2"), &pin);
        assert!(check(&open, Some(CHAINED), 2).is_ok());
        assert!(check(&open, Some(CHAINED), 4).is_err());
    }

    /// Rounds without cards. Batches arrive in their slots while others run or wait.
    struct Fake {
        root: PathBuf,
        ran: Vec<(usize, u8)>,
        unfit: usize,
        fails: usize,
        waits: Vec<usize>,
        idle: Result<Option<&'static str>, String>,
        arrives_as_it_stops: bool,
    }

    impl Fake {
        fn new(name: &str) -> Self {
            let root =
                std::env::temp_dir().join(format!("rapid-session-{name}-{}", std::process::id()));
            let _ = std::fs::remove_dir_all(&root);
            std::fs::create_dir_all(&root).unwrap();
            Self {
                root,
                ran: vec![],
                unfit: 0,
                fails: 0,
                waits: vec![],
                idle: Ok(Some("done")),
                arrives_as_it_stops: false,
            }
        }
        fn submit(&self, n: usize) -> bool {
            let new = self.root.join("incoming");
            std::fs::create_dir_all(&new).unwrap();
            std::fs::write(new.join("plan"), "x").unwrap();
            std::fs::rename(new, slot(&self.root, n)).is_ok()
        }
        fn go(&mut self, planned: usize) -> Result<&'static str, String> {
            let root = self.root.clone();
            session(self, &root, vec![0; planned])
        }
        fn closed(&self) -> Vec<usize> {
            (1..=MAX_ROUNDS)
                .filter(|&n| slot(&self.root, n).is_file())
                .collect()
        }
    }

    impl Drop for Fake {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.root);
        }
    }

    impl Rounds for Fake {
        type Batch = u8;
        fn read(&mut self, n: usize) -> Result<u8, String> {
            assert!(slot(&self.root, n).join("plan").is_file());
            Ok(1)
        }
        fn run(&mut self, n: usize, batch: &u8) -> Result<bool, String> {
            if n == self.fails {
                return Err("control failed".into());
            }
            if n == self.unfit {
                return Ok(false);
            }
            self.ran.push((n, *batch));
            Ok(true)
        }
        fn idle(&mut self, n: usize) -> Result<Option<&'static str>, String> {
            self.waits.push(n);
            if std::mem::take(&mut self.arrives_as_it_stops) {
                assert!(self.submit(n));
            }
            self.idle.clone()
        }
    }

    #[test]
    fn joined_batches_run_before_the_session_closes_its_slot() {
        let mut f = Fake::new("joined");
        for n in 1..=3 {
            assert!(f.submit(n));
        }
        assert_eq!(f.go(1), Ok("done"));
        assert_eq!(f.ran, [(1, 0), (2, 1), (3, 1)]);
        assert_eq!((f.waits.as_slice(), f.closed()), (&[4][..], vec![4]));
        assert!(!f.submit(4));

        // One that takes the slot while the session decides to stop still runs.
        let mut f = Fake::new("late");
        f.arrives_as_it_stops = true;
        assert_eq!(f.go(1), Ok("done"));
        assert_eq!(f.ran, [(1, 0), (2, 1)]);
        assert_eq!((f.waits.as_slice(), f.closed()), (&[2, 3][..], vec![3]));

        let mut f = Fake::new("full");
        for n in 2..=MAX_ROUNDS {
            assert!(f.submit(n));
        }
        assert_eq!(f.go(1), Ok("done"));
        assert_eq!((f.ran.len(), f.waits.len()), (MAX_ROUNDS, 0));
    }

    #[test]
    fn a_round_beyond_the_lease_ends_the_session_and_keeps_earlier_ones() {
        let mut f = Fake::new("lease");
        for n in 1..=4 {
            assert!(f.submit(n));
        }
        f.unfit = 3;
        assert_eq!(f.go(2), Ok("lease"));
        assert_eq!(f.ran, [(1, 0), (2, 0)]);
        assert!(slot(&f.root, 4).is_dir());
        assert_eq!(f.closed(), (5..=MAX_ROUNDS).collect::<Vec<_>>());
        assert!(!f.submit(5));

        let mut f = Fake::new("first");
        f.unfit = 1;
        assert_eq!(f.go(2), Ok("lease"));
        assert!(f.ran.is_empty() && f.waits.is_empty());

        // The queue refuses attempts 90 s before the runner's own deadline.
        assert_eq!(seconds_left(1000, 800), 110);
        assert_eq!(seconds_left(1000, 910), 0);
        assert_eq!(seconds_left(1000, 2000), 0);
        assert_eq!(seconds_left(10, 0), 0);
    }

    #[test]
    fn a_failed_session_leaves_no_slot_to_take() {
        let mut f = Fake::new("failed");
        assert!(f.submit(1) && f.submit(2));
        f.fails = 1;
        assert!(f.go(1).is_err());
        close_free(&f.root, 1).unwrap();
        assert_eq!(f.closed(), (3..=MAX_ROUNDS).collect::<Vec<_>>());
        assert!(slot(&f.root, 2).join("plan").is_file() && !f.submit(3));
        f.idle = Err("queue refused".into());
        f.fails = 0;
        std::fs::remove_file(slot(&f.root, 3)).unwrap();
        assert_eq!(f.go(2), Err("queue refused".into()));
    }

    #[test]
    fn every_sample_is_exact_or_named() {
        let bits = |x: &[f32]| x.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
        let good = [1.0, -0.0];
        let reference = (vec![7], bits(&good));
        let check = |tokens: &[i32], scores: &[f32]| verdict(tokens, scores, Some(&reference));
        assert_eq!(check(&[7], &good), None);
        assert_eq!(check(&[8], &good), Some("wrong-token"));
        assert_eq!(check(&[7], &[1.0, 0.0]), Some("wrong-logits"));
        assert_eq!(check(&[7], &good[..1]), Some("wrong-logits"));
        assert_eq!(check(&[-1], &[1.0, f32::NAN]), Some("nonfinite"));
        assert_eq!(verdict(&[7], &good, None), None);
        assert_eq!(verdict(&[-1], &good, None), Some("wrong-token"));
        assert_eq!(verdict(&[7], &[f32::INFINITY], None), Some("nonfinite"));
    }

    #[test]
    fn a_readout_line_has_one_value_per_timing() {
        assert_eq!(durations(&[]), "-");
        for n in 1..=20u128 {
            let line = durations(&(0..n).collect::<Vec<_>>());
            assert_eq!(line.split(',').count() as u128, n);
        }
        assert_eq!(durations(&[12, 0, 7]), "12,0,7");
    }

    #[test]
    fn a_later_round_must_reproduce_the_first_reference() {
        let trial = |prefix: usize| {
            let line = format!("a\tdecode\t{prefix}\t1\t1\t0\t0\t0\t0,0,0,0,0,0\t-\t-");
            plan::batch(&line).unwrap().remove(0)
        };
        let mut seen = References::default();
        assert!(seen.check(1, &trial(32), &[5], &[1, 2]).is_ok());
        assert!(seen.check(2, &trial(64), &[6], &[3, 4]).is_ok());
        assert!(seen.check(3, &trial(32), &[5], &[1, 2]).is_ok());
        for (token, bits) in [(4, [1, 2]), (5, [1, 3])] {
            let e = seen.check(4, &trial(32), &[token], &bits).unwrap_err();
            assert!(e.contains("since round 3") && e.contains("Discard"), "{e}");
        }
        assert!(seen.check(4, &trial(64), &[6], &[3, 4]).is_ok());
        for i in 2..MAX_REFERENCES {
            assert!(seen.check(5, &trial(64 + 32 * i), &[0], &[0]).is_ok());
        }
        assert!(seen.check(6, &trial(4096), &[0], &[0]).is_err());
        assert!(seen.check(6, &trial(32), &[5], &[1, 2]).is_ok());
    }

    #[test]
    fn graphs_in_native_order_belong_to_the_signature() {
        let signed = |graphs: &[&[Issued]]| {
            let mut out = Vec::new();
            for g in graphs {
                sign(&mut out, g.iter().copied());
            }
            out
        };
        let plain: &[Issued] = &[(0, Kind::Vector, 0, &[]), (1, Kind::Matrix, 64, &[0])];
        let paired: &[Issued] = &[(0, Kind::Vector, 0, &[]), (1, Kind::Reduction, 64, &[0])];
        let joined: &[Issued] = &[
            (0, Kind::Vector, 0, &[]),
            (1, Kind::Reduction, 64, &[0]),
            (2, Kind::Vector, 0, &[]),
            (3, Kind::Reduction, 64, &[2]),
        ];
        let base = signed(&[plain, paired, paired]);
        assert_eq!(base, signed(&[plain, paired, paired]));
        for other in [
            signed(&[plain]),
            signed(&[plain, joined]),
            signed(&[paired, plain, paired]),
            signed(&[plain, plain, plain]),
        ] {
            assert_ne!(base, other);
        }
        for kind in [Kind::Reduction, Kind::Transfer, Kind::Train, Kind::Exchange] {
            assert!(!kind.movable());
        }
        assert!(Kind::Vector.movable() && Kind::Matrix.movable());
    }

    #[test]
    fn all_devices_exactly_once() {
        for n in 1..=MAX_CARDS {
            let cards: Vec<_> = (0..n).collect();
            assert!(check_cards(n, &cards).is_ok());
            assert!(check_cards(n, &cards[..n - 1]).is_err());
            assert!(check_cards(n + 1, &cards).is_err());
            if n > 1 {
                assert!(check_cards(n, &vec![0; n]).is_err());
            }
            let ranges: Vec<_> = (0..n).map(|i| (i * 6, (i + 1) * 6)).collect();
            assert!(coverage(n, 6 * n, &ranges).is_ok());
        }
        assert!(check_cards::<u8>(0, &[]).is_err());
        assert!(check_cards(9, &[0, 1, 2, 3, 4, 5, 6, 7, 8]).is_err());
        for ranges in [
            [(0, 2), (1, 3)],
            [(0, 1), (2, 3)],
            [(1, 2), (2, 3)],
            [(0, 3), (3, 3)],
            [(0, 1), (1, 2)],
        ] {
            assert!(coverage(2, 3, &ranges).is_err());
        }
    }
    #[test]
    fn pipeline_retires_the_whole_group_and_drains_the_tail() {
        for cards in 1..=8 {
            for depth in 1..=cards {
                let mut w = Window::new(17, cards, depth).unwrap();
                assert!(w.ack(0, 0).is_err());
                let mut issued = 0;
                while !w.done() {
                    let start = issued;
                    while let Some(i) = w.issue() {
                        assert_eq!(i, issued);
                        issued += 1;
                    }
                    assert_eq!(issued - start, depth.min(17 - start));
                    for t in (start..issued).rev() {
                        assert!(w.ack(t, cards).is_err());
                        for rank in 0..cards {
                            if t > start || rank + 1 < cards {
                                assert!(w.issue().is_none());
                            }
                            w.ack(t, rank).unwrap();
                            assert!(w.ack(t, rank).is_err());
                        }
                    }
                }
                assert_eq!(issued, 17);
                assert!(w.issue().is_none());
            }
        }
        for (tiles, cards, depth) in [
            (0, 2, 1),
            (1, 1, 0),
            (2, 2, 3),
            (1, 8, 2),
            (8, 1, 2),
            (256, 9, 2),
            (257, 2, 1),
        ] {
            assert!(Window::new(tiles, cards, depth).is_err());
        }
    }
    #[test]
    fn rank_pid_and_operation_are_bound_together() {
        let ok = "3 418 12\tready";
        assert_eq!(receipt(ok, 3, 418, 12), Ok("ready"));
        assert!(receipt(ok, 2, 418, 12).is_err());
        assert!(receipt(ok, 3, 419, 12).is_err());
        assert!(receipt(ok, 3, 418, 1).is_err());
        assert!(receipt(ok, 3, 418, 13).is_err());
        assert!(receipt("0 0 1\t", 0, 0, 1).is_err());
    }

    fn make_walk_from_rows(
        blocks: usize,
        generate: usize,
        vocab_rows: &[Vec<f32>],
        texts: &[Option<i32>],
    ) -> (Walk, plan::Replay) {
        let replay = plan::Replay { generate, window: 0 };
        let mut w = Walk {
            spans: vec![(0, blocks)],
            finite: true,
            ..Default::default()
        };
        assert_eq!(vocab_rows.len(), blocks * replay.checks());
        assert_eq!(texts.len(), vocab_rows.len());
        for (scores, &text) in vocab_rows.iter().zip(texts) {
            let pick = scores
                .iter()
                .enumerate()
                .max_by(|a, b| a.1.total_cmp(b.1))
                .map(|(i, _)| i as i32)
                .unwrap_or(-1);
            w.note(scores, pick, text, None).unwrap();
        }
        (w, replay)
    }

    #[test]
    fn record_bytes_round_trips_and_rejects_damaged_files() {
        for (vocab, generate) in [(5usize, 0usize), (64, 2)] {
            let blocks = 2;
            let count = blocks * (1 + generate);
            let rows: Vec<Vec<f32>> = (0..count)
                .map(|r| (0..vocab).map(|v| ((v * 7 + r * 3) % 19) as f32 * 0.25 - 1.5).collect())
                .collect();
            let texts: Vec<Option<i32>> = (0..count)
                .map(|r| (r % (1 + generate) == generate && r + 1 < count).then_some(1))
                .collect();
            let (w, replay) = make_walk_from_rows(blocks, generate, &rows, &texts);
            let raw = record_bytes(&w, replay);
            let rec = read_record(&raw).unwrap();
            assert_eq!((rec.blocks, rec.generate, rec.near, rec.finite), (blocks, generate, NEAR, true));
            assert_eq!(rec.picks, w.picks);
            assert_eq!(rec.marks, w.marks);
            assert_eq!(rec.rows.len(), count);
            for r in 0..count {
                assert_eq!(rec.rows[r].top.len(), vocab.min(NEAR));
                assert_eq!(rec.rows[r].top, w.near[r].top);
                assert_eq!(rec.rows[r].loss.is_some(), texts[r].is_some());
            }
            assert_eq!(&rec.digest_bytes()[..], &raw[28..28 + 12 * count]);

            // Corrupt magic, version, length, row count, infinite loss, unsorted top, duplicate id, entry after pad.
            let mut bad_magic = raw.clone();
            bad_magic[0] = b'X';
            assert!(read_record(&bad_magic).is_err());

            let mut bad_ver = raw.clone();
            bad_ver[8..12].copy_from_slice(&2u32.to_le_bytes());
            assert!(read_record(&bad_ver).is_err());

            assert!(read_record(&raw[..raw.len() - 1]).is_err());
            let mut extra = raw.clone();
            extra.push(0);
            assert!(read_record(&extra).is_err());

            let mut bad_count = raw.clone();
            bad_count[24..28].copy_from_slice(&(count as u32 + 1).to_le_bytes());
            assert!(read_record(&bad_count).is_err());

            let loss_off = 28 + 16 * count;
            let mut inf_loss = raw.clone();
            inf_loss[loss_off..loss_off + 4].copy_from_slice(&f32::INFINITY.to_le_bytes());
            assert!(read_record(&inf_loss).is_err());

            let top_off = 28 + 20 * count;
            let mut dup_id = raw.clone();
            let first_id = u32::from_le_bytes(dup_id[top_off..top_off + 4].try_into().unwrap());
            dup_id[top_off + 8..top_off + 12].copy_from_slice(&first_id.to_le_bytes());
            assert!(read_record(&dup_id).is_err());

            let mut unsorted = raw.clone();
            unsorted[top_off + 4..top_off + 8].copy_from_slice(&(-10.0f32).to_le_bytes());
            unsorted[top_off + 12..top_off + 16].copy_from_slice(&(10.0f32).to_le_bytes());
            assert!(read_record(&unsorted).is_err());

            if vocab < NEAR {
                let mut after_pad = raw.clone();
                let pad_slot = top_off + (vocab + 1) * 8;
                after_pad[pad_slot..pad_slot + 4].copy_from_slice(&99u32.to_le_bytes());
                after_pad[pad_slot + 4..pad_slot + 8].copy_from_slice(&0.0f32.to_le_bytes());
                assert!(read_record(&after_pad).is_err());
            }
        }
    }

    #[test]
    fn compare_records_tracks_exact_same_tokens_diverged_and_bounds_full_kl() {
        let blocks = 2;
        let generate = 2;
        let count = blocks * (1 + generate);
        let vocab = 128usize;
        let base_scores: Vec<Vec<f32>> = (0..count)
            .map(|r| {
                (0..vocab)
                    .map(|v| if v == r + 3 { 8.0 } else { -0.05 * (v as f32) + 0.01 * (r as f32) })
                    .collect()
            })
            .collect();
        let texts: Vec<Option<i32>> = (0..count)
            .map(|r| (r % (1 + generate) == generate && r + 1 < count).then_some(10))
            .collect();
        let (w_base, replay) = make_walk_from_rows(blocks, generate, &base_scores, &texts);
        let raw_base = record_bytes(&w_base, replay);
        let rec_base = read_record(&raw_base).unwrap();

        // 1. Bit-exact record -> status "ok".
        let exact = compare_records(&rec_base, &rec_base).unwrap();
        assert_eq!((exact.status, exact.wrong, exact.fed_wrong, exact.differ, exact.places), ("ok", 0, 0, 0, 1));
        assert_eq!(exact.apart, 0.0);
        let exact_line = super::compare_record_bytes(&raw_base, &raw_base).unwrap();
        assert!(exact_line.starts_with("RAPID\trecord-compare\tok\t2\t6\t0\t-\t-\t-\t0\t0.000000000\t0.000000000\t1\t"), "{exact_line}");

        // 2. Same greedy tokens, perturbed tail logits -> status "same-tokens", 0 <= bound <= full KL.
        let mut same_tok_scores = base_scores.clone();
        for v in 20..vocab {
            same_tok_scores[1][v] -= 0.4;
            same_tok_scores[2][v] += 0.25;
        }
        let (w_same, _) = make_walk_from_rows(blocks, generate, &same_tok_scores, &texts);
        let rec_same = read_record(&record_bytes(&w_same, replay)).unwrap();
        let cmp_same = compare_records(&rec_base, &rec_same).unwrap();
        assert_eq!((cmp_same.status, cmp_same.wrong, cmp_same.fed_wrong, cmp_same.differ), ("same-tokens", 0, 0, 2));
        assert_eq!(cmp_same.first_differ, Some((replay.predicted(0, 1), 0, 1)));
        assert!(cmp_same.apart > 0.0 && cmp_same.furthest > 0.0);

        // 3. Unfed block-end prediction (k == generate == 2) wrong -> wrong == 1, fed_wrong == 0.
        let mut unfed_scores = base_scores.clone();
        unfed_scores[2][90] = 15.0; // outside base's top-32!
        let (w_unfed, _) = make_walk_from_rows(blocks, generate, &unfed_scores, &texts);
        let raw_unfed = record_bytes(&w_unfed, replay);
        let rec_unfed = read_record(&raw_unfed).unwrap();
        let cmp_unfed = compare_records(&rec_base, &rec_unfed).unwrap();
        let unfed_line = super::compare_record_bytes(&raw_base, &raw_unfed).unwrap();
        assert!(unfed_line.starts_with(&format!("RAPID\trecord-compare\twrong-tokens\t2\t6\t1\t{}\t", replay.predicted(0, 2))), "{unfed_line}");
        assert_eq!((cmp_unfed.status, cmp_unfed.wrong, cmp_unfed.fed_wrong), ("wrong-tokens", 1, 0));
        assert_eq!(cmp_unfed.first.unwrap().position, replay.predicted(0, 2));
        assert!(cmp_unfed.first_fed.is_none());

        // 4. Fed check (k == 0 < generate) wrong -> wrong == 1, fed_wrong == 1.
        let mut fed_scores = base_scores.clone();
        fed_scores[0][100] = 20.0;
        let (w_fed, _) = make_walk_from_rows(blocks, generate, &fed_scores, &texts);
        let rec_fed = read_record(&record_bytes(&w_fed, replay)).unwrap();
        let cmp_fed = compare_records(&rec_base, &rec_fed).unwrap();
        assert_eq!((cmp_fed.status, cmp_fed.wrong, cmp_fed.fed_wrong), ("wrong-tokens", 1, 1));
        assert_eq!(cmp_fed.first_fed.unwrap().position, replay.predicted(0, 0));

        // 5. Verify Bregman KL lower bound <= true full-vocabulary KL across all differing cases.
        let full_kl = |p_scores: &[f32], q_scores: &[f32]| -> f64 {
            let lp_z = lse(p_scores);
            let lq_z = lse(q_scores);
            p_scores
                .iter()
                .zip(q_scores)
                .map(|(&sp, &sq)| {
                    let lp = f64::from(sp) - lp_z;
                    let lq = f64::from(sq) - lq_z;
                    lp.exp() * (lp - lq)
                })
                .sum()
        };
        for other_scores in [&same_tok_scores, &unfed_scores, &fed_scores] {
            let (w_o, _) = make_walk_from_rows(blocks, generate, other_scores, &texts);
            let rec_o = read_record(&record_bytes(&w_o, replay)).unwrap();
            for i in 0..count {
                let bound = record_row_divergence(&rec_base.rows[i], rec_base.near, &rec_o.rows[i], rec_o.near).unwrap();
                let truth = full_kl(&base_scores[i], &other_scores[i]);
                assert!(bound >= 0.0 && bound <= truth + 1e-5, "row {i}: bound={bound} truth={truth}");
            }
        }

        // 6. Incompatible geometry and narrower vocabulary are refused.
        let (w_short, rep_short) = make_walk_from_rows(1, generate, &base_scores[..3], &texts[..3]);
        let rec_short = read_record(&record_bytes(&w_short, rep_short)).unwrap();
        assert!(compare_records(&rec_base, &rec_short).is_err());

        let narrow_scores: Vec<Vec<f32>> = (0..count).map(|_| vec![1.0, 0.5, 0.0, -0.5]).collect();
        let (w_narrow, _) = make_walk_from_rows(blocks, generate, &narrow_scores, &texts);
        let rec_narrow = read_record(&record_bytes(&w_narrow, replay)).unwrap();
        assert!(compare_records(&rec_base, &rec_narrow).is_err());
    }
}
