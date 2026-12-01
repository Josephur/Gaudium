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

/// What the features hand a request.
#[derive(Debug, Clone, PartialEq)]
pub enum Item {
    Radar(RadarFrame),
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

    /// Everything pushed since the last call, oldest first.
    pub fn drain(&self) -> Vec<Item> {
        self.inner.queue.lock().unwrap().drain(..).collect()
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
            t2.note_stale();
            t2.done();
        });
        assert!(t.wait_idle(Duration::from_secs(2)));
        h.join().unwrap();
        assert_eq!(t.unused(), (0, 1));
    }
}
