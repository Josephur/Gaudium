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

/// Radar frames for one generation run, independent of the client readout queue.
/// Only the radar worker publishes, in step order. Each begin (including a resumed
/// generation) creates a new handle, so a late result stays with its original run.
#[derive(Clone, Default)]
pub(crate) struct RadarShadow {
    frames: Arc<Mutex<RecentFrames>>,
}

#[derive(Default)]
struct RecentFrames {
    previous: Option<Arc<RadarFrame>>,
    latest: Option<Arc<RadarFrame>>,
}

impl RadarShadow {
    pub(super) fn publish(&self, frame: RadarFrame) {
        let frame = Arc::new(frame);
        let mut frames = self.frames.lock().unwrap();
        let previous = frames.latest.replace(frame);
        let evicted = std::mem::replace(&mut frames.previous, previous);
        drop(frames);
        drop(evicted);
    }

    /// The previous and latest completed frames at the instant a launch chooses its
    /// width. A busy publisher or a run with no scores yet yields no observation.
    pub(crate) fn snapshot(&self) -> Option<(Option<Arc<RadarFrame>>, Arc<RadarFrame>)> {
        let frames = self.frames.try_lock().ok()?;
        Some((frames.previous.clone(), frames.latest.clone()?))
    }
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

/// What the features hand a request.
#[derive(Debug, Clone, PartialEq)]
pub enum Item {
    Radar(RadarFrame),
    Probes(ProbeFrame),
}

#[derive(Default)]
struct Inner {
    queue: Mutex<VecDeque<Item>>,
    /// Reports sent to a feature thread and not yet answered or dropped.
    pending: AtomicU64,
    /// Reports whose answer was not used: superseded by a later step, or computed from a buffer
    /// a later step may have been writing.
    superseded: AtomicU64,
    stale: AtomicU64,
    /// Reply tokens that came before the generation now running (a reply that was resumed).
    base: AtomicU64,
    /// Runs that were cut short, as (their base, the reply tokens kept of them): the rows a
    /// step computed for tokens past the cut are of tokens the reply does not have.
    cuts: Mutex<Vec<(u64, u64)>>,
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

    /// Everything pushed since the last call, oldest first, without the probe rows of tokens
    /// past a cut of their run.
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
                other => Some(other),
            })
            .collect()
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

    pub fn note_stale(&self) {
        self.inner.stale.fetch_add(1, Ordering::Relaxed);
    }

    pub fn pending(&self) -> u64 {
        self.inner.pending.load(Ordering::Acquire)
    }

    /// `(superseded, stale)` reports so far.
    pub fn unused(&self) -> (u64, u64) {
        (self.inner.superseded.load(Ordering::Relaxed), self.inner.stale.load(Ordering::Relaxed))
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

    fn frame(step: u64) -> Item {
        Item::Radar(RadarFrame { step, gen_from: 0, gen_to: 1, chunk_tokens: 32, scores: vec![1], exp: 0, core_us: 1.0 })
    }

    #[test]
    fn a_decision_can_skip_a_frame_the_worker_is_publishing() {
        let shadow = RadarShadow::default();
        let guard = shadow.frames.lock().unwrap();
        assert!(shadow.snapshot().is_none());
        drop(guard);
        let Item::Radar(f) = frame(0) else { unreachable!() };
        shadow.publish(f);
        assert!(shadow.snapshot().is_some());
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
            t2.note_stale();
            t2.done();
        });
        assert!(t.wait_idle(Duration::from_secs(2)));
        h.join().unwrap();
        assert_eq!(t.unused(), (0, 1));
    }
}
