//! What a request receives beside its tokens from the features on the NIC cores, and the queue
//! it travels in.
//!
//! A request that asks for it carries an [`InsightTap`] in its generation parameters (as it
//! carries a log-probability tap). The engine's decode loop reports every collected step to the
//! features; their threads talk to the cores and push what comes back into the tap; whoever
//! streams the reply drains it. The decode loop never waits for a core: a report is one channel
//! send.

use std::collections::VecDeque;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

/// One set of radar scores: how much the queries of one decode step resemble each chunk of the
/// context.
#[derive(Debug, Clone, PartialEq)]
pub struct RadarFrame {
    /// The step (0 = the request's first decode step), and the generated tokens whose rows it
    /// scored: indices `gen_from..gen_to` of the reply.
    pub step: u64,
    pub gen_from: u64,
    pub gen_to: u64,
    /// Context positions per chunk, and the chunks that hold a summary so far.
    pub chunk_tokens: u64,
    /// One score per summarised chunk, in units of `2^exp`.
    pub scores: Vec<i32>,
    pub exp: i32,
    /// Time the core spent on the scores.
    pub core_us: f32,
}

/// The probe values of the accepted rows of one decode step.
#[derive(Debug, Clone, PartialEq)]
pub struct ProbeFrame {
    pub step: u64,
    /// Reply tokens that came before the run this step is of (`InsightTap::base` when the step
    /// was reported): which run of a resumed reply the rows belong to.
    pub base: u64,
    /// Row `i` is reply token `gen_from + i`.
    pub gen_from: u64,
    /// `values[row][probe]`: above zero reads as "yes".
    pub values: Vec<Vec<f32>>,
    /// Time the core spent on the step's rows.
    pub core_us: f32,
}

/// The steering readings of the accepted rows of one decode step (`--steer`): how far each
/// token's hidden rows point along the patch's directions, and the dose its rule set.
#[derive(Debug, Clone, PartialEq)]
pub struct SteerFrame {
    pub step: u64,
    /// As in [`ProbeFrame`]: the run of a resumed reply, and the reply token of row 0.
    pub base: u64,
    pub gen_from: u64,
    /// `dot[row][layer]`: the hidden row's `h . r`; `norm[row][layer]`: its length `|h|`.
    /// `None` marks a layer whose row was not kept/read for this frame (serialized as JSON `null`,
    /// distinct from a real `Some(0.0)` measurement).
    pub dot: Vec<Vec<Option<f32>>>,
    pub norm: Vec<Vec<Option<f32>>>,
    /// The lane's dose before the step's rows, and after each of them (the dose a projection
    /// takes for the token that follows the row).
    pub alpha_in: f32,
    pub alpha: Vec<f32>,
    /// The rule's state after the rows; the rows of this step that fired it; the same and the
    /// rows the rule saw since the request began.
    pub armed: bool,
    pub fired: u32,
    pub fired_all: u32,
    pub rows_all: u32,
    /// The lane's mode for this step: "off", "auto" or "manual".
    pub mode: &'static str,
    /// Hidden values of the step that hit the core's fixed-point limit.
    pub saturated: u32,
    /// Time the core spent on the step's rows.
    pub core_us: f32,
    /// The dose the projection ran with for these rows (`None`: this model's steps do not apply
    /// one, `steer::apply_status_for`).
    pub applied: Option<f32>,
    /// The frame is the prompt boundary's: one row, the prompt's last token (or the token the
    /// patch's prompt reading names), read before the first reply token (`gen_from` is 0 and
    /// names no reply token). In mode auto the rule's verdict on this row sets the reply's dose.
    pub prompt: bool,
    /// A prompt frame whose verdict came from one of the patch's prompt readings: which one, and
    /// what it read (`dot` and `norm` are the trigger layer's of the same row). `None`: the
    /// verdict came from the trigger layer's own reading, the one in `dot`.
    pub reading: Option<(usize, f32)>,
}

/// What the features hand a request.
#[derive(Debug, Clone, PartialEq)]
pub enum Item {
    Radar(RadarFrame),
    Probes(ProbeFrame),
    Steer(SteerFrame),
}

/// The feature threads that report into a tap.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Feature {
    Radar = 0,
    Probes = 1,
    Steer = 2,
}

#[derive(Default)]
struct Inner {
    job: Option<u64>,
    queue: Mutex<VecDeque<Item>>,
    /// Reports sent to a feature thread and not yet answered or dropped.
    pending: AtomicU64,
    /// Reports whose answer was not used: superseded by a later step, or computed from a buffer
    /// a later step may have been writing.
    superseded: AtomicU64,
    /// Stale reports, by the feature that dropped them ([`Feature`] order).
    stale: [AtomicU64; 3],
    /// Reply tokens that came before the generation now running (a reply that was resumed).
    base: AtomicU64,
    /// Runs that were cut short, as (their base, the reply tokens kept of them): the rows a
    /// step computed for tokens past the cut are of tokens the reply does not have.
    cuts: Mutex<Vec<(u64, u64)>>,
    /// Why some of the request's steps give no readout (a decode loop that cannot report them),
    /// and whether the reason was handed out already.
    no_readout: Mutex<(Option<String>, bool)>,
}

/// A request's tap: the queue the features push into, and counts of what they could not use.
#[derive(Clone, Default)]
pub struct InsightTap {
    inner: Arc<Inner>,
}

impl std::fmt::Debug for InsightTap {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("InsightTap").field("pending", &self.pending()).finish()
    }
}

impl InsightTap {
    pub fn new() -> Self {
        Self::default()
    }

    /// Retain the worker request ID independently of the slot and token base.
    pub fn for_job(job: u64) -> Self {
        Self { inner: Arc::new(Inner { job: Some(job), ..Inner::default() }) }
    }

    /// Whether both taps belong to the same request.
    pub fn same_request(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.inner, &other.inner)
    }

    pub fn job(&self) -> Option<u64> {
        self.inner.job
    }

    /// Says how many reply tokens came before the generation about to run, so that the readouts
    /// of a reply generated in two runs number its tokens as the reply does.
    pub fn set_base(&self, tokens: u64) {
        self.inner.base.store(tokens, Ordering::Release);
    }

    pub fn base(&self) -> u64 {
        self.inner.base.load(Ordering::Acquire)
    }

    pub fn push(&self, item: Item) {
        self.inner.queue.lock().unwrap().push_back(item);
    }

    /// The run now going on is cut after reply token `kept` (exclusive): what a step computed
    /// for later tokens is dropped when it is drained, also when it arrives after this call.
    /// (A thinking budget closes the reasoning in the middle of a step: the step's later rows
    /// are of tokens the server never keeps, and the tokens that follow in the reply, the closing
    /// marker and the resumed answer, are other tokens.)
    pub fn cut_run(&self, kept: u64) {
        self.inner.cuts.lock().unwrap().push((self.base(), kept));
    }

    /// Everything pushed since the last call, oldest first, without the probe and steering rows
    /// of tokens past a cut of their run.
    pub fn drain(&self) -> Vec<Item> {
        let cuts = self.inner.cuts.lock().unwrap().clone();
        self.inner
            .queue
            .lock()
            .unwrap()
            .drain(..)
            .filter_map(|item| match item {
                Item::Probes(mut f) => {
                    if let Some(&(_, kept)) = cuts.iter().find(|&&(base, _)| base == f.base) {
                        f.values.truncate(kept.saturating_sub(f.gen_from) as usize);
                    }
                    (!f.values.is_empty()).then_some(Item::Probes(f))
                }
                Item::Steer(mut f) => {
                    // (the prompt boundary's row is of no reply token: no cut drops it)
                    if let Some(&(_, kept)) = cuts.iter().filter(|_| !f.prompt).find(|&&(base, _)| base == f.base) {
                        let n = kept.saturating_sub(f.gen_from) as usize;
                        f.dot.truncate(n);
                        f.norm.truncate(n);
                        f.alpha.truncate(n);
                    }
                    (!f.dot.is_empty()).then_some(Item::Steer(f))
                }
                other => Some(other),
            })
            .collect()
    }

    /// Some steps of the request give no readout, for `why` (the first reason is kept).
    pub fn no_readout(&self, why: &str) {
        let mut n = self.inner.no_readout.lock().unwrap();
        if n.0.is_none() {
            n.0 = Some(why.to_string());
        }
    }

    /// The reason some steps give no readout, once (`None` after the first call, or when every
    /// step reported).
    pub fn take_no_readout(&self) -> Option<String> {
        let mut n = self.inner.no_readout.lock().unwrap();
        if n.1 {
            return None;
        }
        let r = n.0.clone();
        n.1 = r.is_some();
        r
    }

    /// The reason some steps give no readout, if any.
    pub fn no_readout_reason(&self) -> Option<String> {
        self.inner.no_readout.lock().unwrap().0.clone()
    }

    /// A report went to a feature thread.
    pub fn sent(&self) {
        self.inner.pending.fetch_add(1, Ordering::AcqRel);
    }

    /// A feature thread is done with a report (answered, superseded or stale).
    pub fn done(&self) {
        self.inner.pending.fetch_sub(1, Ordering::AcqRel);
    }

    pub fn note_superseded(&self) {
        self.inner.superseded.fetch_add(1, Ordering::Relaxed);
    }

    pub fn note_stale(&self, of: Feature) {
        self.inner.stale[of as usize].fetch_add(1, Ordering::Relaxed);
    }

    /// Reports of feature `of` dropped as stale so far.
    pub fn stale_of(&self, of: Feature) -> u64 {
        self.inner.stale[of as usize].load(Ordering::Relaxed)
    }

    pub fn pending(&self) -> u64 {
        self.inner.pending.load(Ordering::Acquire)
    }

    /// `(superseded, stale)` reports so far (stale: of every feature).
    pub fn unused(&self) -> (u64, u64) {
        let stale = self.inner.stale.iter().map(|a| a.load(Ordering::Relaxed)).sum();
        (self.inner.superseded.load(Ordering::Relaxed), stale)
    }

    /// Waits until the feature threads have answered every report, at most `limit`. For the end
    /// of a reply, after its last token: the last steps' answers are still on their way.
    pub fn wait_idle(&self, limit: Duration) -> bool {
        let t0 = Instant::now();
        while self.pending() > 0 {
            if t0.elapsed() > limit {
                return false;
            }
            std::thread::sleep(Duration::from_micros(200));
        }
        true
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn probe_rows_past_a_cut_of_their_run_are_dropped_and_the_next_run_keeps_its_own() {
        let rows = |n: usize| vec![vec![1.0f32]; n];
        let pf = |base: u64, from: u64, n: usize| Item::Probes(ProbeFrame { step: 0, base, gen_from: from, values: rows(n), core_us: 1.0 });
        let lens = |items: &[Item]| -> Vec<(u64, usize)> {
            items
                .iter()
                .map(|i| match i {
                    Item::Probes(f) => (f.gen_from, f.values.len()),
                    Item::Radar(f) => (f.gen_from, 0),
                    Item::Steer(f) => (f.gen_from, f.dot.len()),
                })
                .collect()
        };
        let tap = InsightTap::new();
        // a step of 8 rows at reply tokens 16..24; nothing is cut: all of it goes out
        tap.push(pf(0, 16, 8));
        assert_eq!(lens(&tap.drain()), vec![(16, 8)]);
        // the reasoning is closed after reply token 19 (20 kept), in the middle of the step at 16..24
        tap.push(pf(0, 8, 8)); // an earlier step: untouched
        tap.push(pf(0, 16, 8));
        tap.cut_run(20);
        // (a step that arrives after the cut is cut as well; one wholly past it leaves nothing)
        tap.push(pf(0, 24, 4));
        // the reply goes on: two marker tokens, then the resumed run from token 22
        tap.set_base(22);
        tap.push(pf(22, 22, 5));
        assert_eq!(lens(&tap.drain()), vec![(8, 8), (16, 4), (22, 5)]);
    }

    #[test]
    fn steering_rows_past_a_cut_are_dropped_with_their_doses() {
        let sf = |from: u64, n: usize| {
            Item::Steer(SteerFrame {
                step: 0,
                base: 0,
                gen_from: from,
                dot: vec![vec![Some(1.0), Some(2.0)]; n],
                norm: vec![vec![Some(3.0), Some(4.0)]; n],
                alpha_in: 0.0,
                alpha: vec![0.5; n],
                armed: true,
                fired: 1,
                fired_all: 1,
                rows_all: n as u32,
                mode: "auto",
                saturated: 0,
                core_us: 1.0,
                applied: None,
                prompt: false,
                reading: None,
            })
        };
        let tap = InsightTap::new();
        tap.push(sf(16, 8));
        tap.cut_run(20);
        tap.push(sf(24, 4));
        let out = tap.drain();
        assert_eq!(out.len(), 1);
        let Item::Steer(f) = &out[0] else { panic!() };
        assert_eq!((f.dot.len(), f.norm.len(), f.alpha.len()), (4, 4, 4));
    }

    fn frame(step: u64) -> Item {
        Item::Radar(RadarFrame { step, gen_from: 0, gen_to: 1, chunk_tokens: 32, scores: vec![1], exp: 0, core_us: 1.0 })
    }

    #[test]
    fn a_tap_hands_items_over_in_order_and_once() {
        let t = InsightTap::new();
        let t2 = t.clone();
        t2.push(frame(0));
        t2.push(frame(1));
        assert_eq!(t.drain(), vec![frame(0), frame(1)]);
        assert!(t.drain().is_empty());
    }

    #[test]
    fn waiting_ends_when_the_reports_are_answered_or_the_limit_passes() {
        let t = InsightTap::new();
        assert!(t.wait_idle(Duration::from_millis(1)));
        t.sent();
        assert!(!t.wait_idle(Duration::from_millis(2)));
        let t2 = t.clone();
        let h = std::thread::spawn(move || {
            std::thread::sleep(Duration::from_millis(5));
            t2.note_stale(Feature::Probes);
            t2.done();
        });
        assert!(t.wait_idle(Duration::from_secs(2)));
        h.join().unwrap();
        assert_eq!(t.unused(), (0, 1));
        // each feature's count is its own
        assert_eq!((t.stale_of(Feature::Probes), t.stale_of(Feature::Radar)), (1, 0));
    }
}
