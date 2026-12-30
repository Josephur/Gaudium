//! The ring that carries accepted tokens from the engine to the learner.
//!
//! Each run pins one inference revision. Supervision crosses the boundary
//! only after the verifier has committed a prefix, including its correction.
use super::{
    config::MAX_GOALS,
    curriculum::{Curriculum, Segments, UNCLASSIFIED},
    model::{Example, History, Model, Row, TOP},
};
use crate::tokenizer::Tokenizer;
use std::{
    collections::VecDeque,
    sync::{
        atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering},
        Arc, Mutex, OnceLock,
    },
    time::{Duration, Instant},
};

pub(crate) struct Ring {
    items: Mutex<VecDeque<Example>>,
    teacher_only: bool,
    // Updated under the queue mutex. Status and readiness checks must not
    // contend with a producer trying to publish a verified block.
    queued: AtomicUsize,
    pub capacity: usize,
    pub dropped: AtomicU64,
    pub enabled: AtomicBool,
    epoch: AtomicU64,
    consumer: OnceLock<std::thread::Thread>,
}
impl Ring {
    pub fn new(bytes: usize, teacher_only: bool) -> Result<Self, String> {
        // TODO(rusty-bends-overhaul): all writes evict before adding, never exceeding the pre-reserved capacity.
        let capacity = (bytes / std::mem::size_of::<Example>()).min(1 << 20);
        let items = VecDeque::new();
        if capacity == 0 {
            return Err("DFusion buffer cannot hold an example".into());
        }
        Ok(Self {
            items: Mutex::new(items),
            teacher_only,
            queued: AtomicUsize::new(0),
            capacity,
            dropped: AtomicU64::new(0),
            enabled: AtomicBool::new(false),
            epoch: AtomicU64::new(0),
            consumer: OnceLock::new(),
        })
    }
    /// The progress lock serializes activation with freeze and promotion.
    /// Allocate before admitting samples, and release a dormant queue in full.
    pub fn set_enabled(&self, enabled: bool) -> Result<(), String> {
        if enabled == self.enabled.load(Ordering::Acquire) {
            return Ok(());
        }
        let mut queue = self.items.lock().unwrap();
        if enabled {
            let extra = self.capacity.saturating_sub(queue.len());
            queue
                .try_reserve_exact(extra)
                .map_err(|e| format!("DFusion ring allocation: {e}"))?;
        } else {
            self.invalidate();
            *queue = VecDeque::new();
            self.queued.store(0, Ordering::Release);
        }
        self.enabled.store(enabled, Ordering::Release);
        Ok(())
    }
    pub fn len(&self) -> usize {
        self.queued.load(Ordering::Acquire)
    }
    pub fn clear(&self) {
        let mut queue = self.items.lock().unwrap();
        queue.clear();
        self.queued.store(0, Ordering::Release);
    }
    pub fn invalidate(&self) {
        self.epoch.fetch_add(1, Ordering::AcqRel);
    }
    pub fn register_consumer(&self) {
        let _ = self.consumer.set(std::thread::current());
    }
    /// Return the empty-to-ready edge. The producer notifies the learner
    /// after publishing the rest of this bounded group.
    #[must_use]
    fn push(&self, samples: &[Example], epoch: u64) -> bool {
        if samples.is_empty() || !self.enabled.load(Ordering::Acquire) {
            return false;
        }
        // Batch teachers publish after a lane finishes. Many replies can
        // finish in the same step. Serialize only their bounded copies,
        // never token classification, optimizer work or waits for space.
        // A live verifier must still be able to start its next step.
        let mut queue = if self.teacher_only {
            self.items.lock().unwrap()
        } else if let Ok(queue) = self.items.try_lock() {
            queue
        } else {
            self.dropped
                .fetch_add(samples.len() as u64, Ordering::Relaxed);
            return false;
        };
        // TODO(rusty-bends-overhaul): a teacher delayed by another writer
        // cannot publish across a pause, even if learning has resumed.
        if !self.enabled.load(Ordering::Relaxed) || self.epoch.load(Ordering::Acquire) != epoch {
            return false;
        }
        let wake = queue.is_empty();
        for &sample in samples {
            if queue.len() >= self.capacity {
                queue.pop_front();
                self.dropped.fetch_add(1, Ordering::Relaxed);
            }
            queue.push_back(sample);
        }
        self.queued.store(queue.len(), Ordering::Release);
        wake
    }
    pub fn pop(&self, limit: usize) -> Vec<Example> {
        let mut samples = Vec::with_capacity(limit.min(self.capacity));
        let mut q = self.items.lock().unwrap();
        let n = q.len().min(limit);
        samples.extend(q.drain(..n));
        self.queued.store(q.len(), Ordering::Release);
        samples
    }
}

// Flat layout matches DSpine's 16 candidate columns per row. The first
// column group describes the anchor. Each transition is [prev][next].
pub(crate) const EDGES: usize = 15;
pub(crate) const CANDIDATES: usize = (EDGES + 1) * TOP;
pub(crate) const SCORES: usize = EDGES * TOP * TOP;
pub(crate) const SCALES: usize = (EDGES + 1) * 64;

#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct Observed {
    pub languages: u16,
    pub elapsed: Duration,
    pub accepted: [u32; MAX_GOALS],
    pub proposed: [u32; MAX_GOALS],
    // Seed lookups that produced no block. Never count these as rejections.
    pub unmatched: [u32; MAX_GOALS],
    pub frames: u64,
    pub unassigned: u32,
    pub labelled: u32,
    pub detected: u32,
}

pub(crate) struct Observation {
    pub ring: Arc<Ring>,
    pub course: Arc<Curriculum>,
    pub tokenizer: Arc<Tokenizer>,
    pub explicit: Option<u8>,
    pub task: u8,
    pub collect: bool,
}

struct Run {
    model: Option<Arc<Model>>,
    observation: Option<Observation>,
    history: History,
    pending: Vec<Example>,
    stats: Observed,
    epoch: u64,
    observed_tokens: usize,
    segment: Segments,
}

// Capture-only readbacks wait until the preceding cost fits the requested
// fraction of elapsed decode time. The first sample establishes that cost.
struct Budget {
    ppm: u32,
    first: OnceLock<Instant>,
    nanos: AtomicU64,
}
impl Budget {
    fn eligible(&self) -> bool {
        let Some(start) = self.first.get() else {
            return true;
        };
        self.nanos.load(Ordering::Relaxed) as u128 * 1_000_000
            <= start.elapsed().as_nanos().saturating_mul(self.ppm as u128)
    }
    fn charge(&self, d: Duration) {
        self.first.get_or_init(Instant::now);
        let n = d.as_nanos().min(u64::MAX as u128) as u64;
        // This accumulator belongs to a single request, u64 covers over 580 years.
        self.nanos.fetch_add(n, Ordering::Relaxed);
    }
}

/// A request-scoped callback. Transport-only taps live in a Direct child,
/// with the learning state and privacy policy held by its parent.
#[derive(Clone)]
pub struct Tap {
    pub(crate) stride: u32,
    pub(crate) active: bool,
    run: Option<Arc<Mutex<Run>>>,
    budget: Option<Arc<Budget>>,
}
impl std::fmt::Debug for Tap {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("DFusion")
            .field("stride", &self.stride)
            .field("active", &self.active)
            .finish()
    }
}
impl Tap {
    /// Exercise the live proposal protocol before the first optimizer step.
    #[cfg(test)]
    pub(crate) fn untrained_seed() -> Self {
        Self::test_seed(&[])
    }

    #[cfg(test)]
    pub(crate) fn test_seed(examples: &[(&[u32], u32)]) -> Self {
        let mut model = Model::new(super::Backend::Seed, 4).unwrap();
        for &(tokens, target) in examples {
            let mut history = History::default();
            for &id in tokens {
                history.push(id);
            }
            model
                .learn(
                    &Example {
                        history,
                        row: Row::default(),
                        target,
                        position: 0,
                        group: 0,
                    },
                    0.01,
                )
                .unwrap();
        }
        Self::new(Some(Arc::new(model)), None, 0, History::default())
    }

    pub(crate) fn new(
        model: Option<Arc<Model>>,
        observation: Option<Observation>,
        stride: u32,
        history: History,
    ) -> Self {
        let epoch = observation
            .as_ref()
            .map_or(0, |o| o.ring.epoch.load(Ordering::Acquire));
        Self {
            stride,
            active: model.is_some(),
            budget: None,
            run: Some(Arc::new(Mutex::new(Run {
                model,
                observation,
                epoch,
                observed_tokens: 0,
                history,
                pending: Vec::with_capacity(EDGES),
                stats: Observed::default(),
                segment: Segments::default(),
            }))),
        }
    }
    pub(crate) fn remote(stride: u32, active: bool) -> Self {
        Self {
            stride,
            active,
            run: None,
            budget: None,
        }
    }
    pub(crate) fn with_limit(mut self, ppm: u32) -> Self {
        if ppm != 0 && !self.active && self.stride != 0 {
            self.budget = Some(Arc::new(Budget {
                ppm,
                first: OnceLock::new(),
                nanos: AtomicU64::new(0),
            }));
        }
        self
    }
    pub(crate) fn limit(&self) -> u32 {
        self.budget.as_ref().map_or(0, |b| b.ppm)
    }
    pub(crate) fn due(&self, step: u64) -> bool {
        self.wants(step) && self.budget.as_ref().is_none_or(|b| b.eligible())
    }
    pub(crate) fn wants(&self, step: u64) -> bool {
        self.active || self.stride != 0 && step.is_multiple_of(self.stride as u64)
    }
    pub(crate) fn observed(&self) -> Observed {
        self.run
            .as_ref()
            .map(|r| r.lock().unwrap().stats)
            .unwrap_or_default()
    }
    pub(crate) fn charge(&self, d: Duration) {
        if let Some(b) = &self.budget {
            b.charge(d)
        }
        if let Some(r) = &self.run {
            let mut run = r.lock().unwrap();
            run.stats.elapsed = run.stats.elapsed.saturating_add(d);
        }
    }
    pub(crate) fn seed_chain(&self, generated: &[i32], len: usize) -> Result<Vec<i32>, String> {
        self.seed_rows(generated, len, false)
    }
    /// For an owner with interchangeable single-row and block programs.
    /// An anchor on its own asks the target to choose one token. Try again
    /// after that commit, even if the first part of the reply was unfamiliar.
    pub(crate) fn seed_or_anchor(&self, generated: &[i32], len: usize) -> Result<Vec<i32>, String> {
        self.seed_rows(generated, len, true)
    }
    fn seed_rows(&self, generated: &[i32], len: usize, adaptive: bool) -> Result<Vec<i32>, String> {
        if !(2..=32).contains(&len) {
            return Err("DFusion block must have 2 to 32 rows".into());
        }
        let mut run = self
            .run
            .as_ref()
            .ok_or("missing DFusion seed state")?
            .lock()
            .unwrap();
        let model = run.model.as_deref().ok_or("no promoted DFusion seed")?;
        // The verifier supplies the entire completion. The observer's history
        // already contains the committed prefix when capture is on. Rebuilding
        // from this bounded suffix makes predictions independent of capture.
        let mut h = History::default();
        for &id in &generated[generated.len().saturating_sub(super::model::HISTORY)..] {
            h.push(id as u32)
        }
        let anchor = *generated.last().ok_or("DFusion needs an anchor")?;
        if adaptive && !model.supports(h)? {
            // A sleeping head sees no labels. Count actual lookups only,
            // excluding K=0 requests, context tails and disabled capture.
            if run.observation.as_ref().is_some_and(|o| !o.collect) {
                let group = run.group() as usize;
                if let Some(n) = run.stats.unmatched.get_mut(group) {
                    *n = n.saturating_add(1);
                }
            }
            return Ok(vec![anchor]);
        }
        let mut out = vec![anchor; len];
        model.propose(h, &mut out[1..])?;
        Ok(out)
    }
    pub(crate) fn seed_labels(&self, ids: &[i32]) {
        self.seed_progress(ids, 0, 0)
    }
    /// A growing sequence is shared with the normal verifier. At shutdown
    /// the same method accepts any tail generated by a K=0 fallback. Only
    /// emitted IDs are labels, even on a truncated final verification step.
    pub(crate) fn seed_progress(&self, ids: &[i32], proposed: usize, accepted: usize) {
        let Some(cell) = &self.run else { return };
        let mut run = cell.lock().unwrap();
        let Some(o) = &run.observation else { return };
        if ids.len() <= run.observed_tokens {
            return;
        }
        let collect = o.collect;
        let burst = o.ring.capacity.min(4096);
        run.count(proposed, accepted);
        run.pending.clear();
        // A K=0 reply can arrive all at once. Waking after the first
        // chunk makes the consumer compete with the remaining try_locks.
        // TODO(rusty-bends-overhaul): stage at most 64 labels and notify
        // on any ready edge within min(capacity, 4096) input tokens.
        for group in ids[run.observed_tokens..].chunks(burst) {
            let mut wake = false;
            for chunk in group.chunks(64) {
                for &token in chunk {
                    if collect && !run.history.ids().is_empty() {
                        let sample = Example {
                            history: run.history,
                            row: Row::default(),
                            target: token as u32,
                            position: 0,
                            group: run.group(),
                        };
                        run.pending.push(sample);
                    }
                    run.observe_token(token);
                }
                wake |= run.publish();
            }
            if wake {
                run.wake();
            }
        }
        run.observed_tokens = ids.len();
    }
    // TODO(rusty-bends-overhaul): a learned proposal may replace only the suffix, never the verified anchor or target decisions.
    pub(crate) fn lattice(
        &self,
        ids: &mut [u32],
        cand: &[u32],
        scores: &[u32],
        rms: &[u32],
        vocab: u32,
        step: u64,
    ) -> Result<(), String> {
        if ids.len() != EDGES + 1
            || cand.len() != CANDIDATES
            || scores.len() != SCORES
            || rms.len() != SCALES
            || cand[TOP..].iter().any(|&id| id >= vocab)
        {
            return Err("invalid DFusion lattice dimension or token".into());
        }
        let mut run = self
            .run
            .as_ref()
            .ok_or("missing local DFusion tap")?
            .lock()
            .unwrap();
        if run.history.ids().last() != Some(&ids[0]) || !run.pending.is_empty() {
            return Err("DFusion proposal and verifier lost alignment".into());
        }
        let collect = run.observation.as_ref().is_some_and(|o| o.collect)
            && self.stride != 0
            && step.is_multiple_of(self.stride as u64);
        let mut previous = 0;
        let mut history = run.history;
        let mut result = [0; EDGES];
        for edge in 0..EDGES {
            let scale = f32::from_bits(rms[(edge + 1) * 64]);
            let mut row = Row {
                len: TOP as u8,
                ..Row::default()
            };
            row.ids
                .copy_from_slice(&cand[(edge + 1) * TOP..(edge + 2) * TOP]);
            if row
                .ids
                .iter()
                .enumerate()
                .any(|(i, id)| row.ids[..i].contains(id))
            {
                run.pending.clear();
                return Ok(());
            }
            let base = (edge * TOP + previous) * TOP;
            if !scale.is_finite() || scale <= 0. {
                run.pending.clear();
                return Ok(());
            }
            for (v, &s) in row.scores.iter_mut().zip(&scores[base..base + TOP]) {
                *v = f32::from_bits(s) / scale;
                if !v.is_finite() {
                    run.pending.clear();
                    return Ok(());
                }
            }
            let chosen = if let Some(model) = &run.model {
                model.pick(history, edge, &row)
            } else {
                // A capture-only run follows exactly the chain supplied by the device.
                let Some(i) = row.ids.iter().position(|&v| v == ids[edge + 1]) else {
                    run.pending.clear();
                    return Ok(());
                };
                i
            };
            if collect {
                run.pending.push(Example {
                    history,
                    row,
                    target: 0,
                    position: edge as u8,
                    group: UNCLASSIFIED,
                })
            }
            previous = chosen;
            result[edge] = row.ids[chosen];
            history.push(result[edge]);
        }
        if run.model.is_some() {
            ids[1..].copy_from_slice(&result);
        }
        run.stats.frames += 1;
        Ok(())
    }
    /// A block drafter can expose just its chosen tokens. Build the
    /// correction shortlist locally from learned successors and the
    /// original proposal. No logits or hidden states have to leave the card.
    // TODO(rusty-bends-overhaul): validate the complete block before replacing
    // any token, and always leave its verified anchor unchanged.
    pub(crate) fn block_proposals(
        &self,
        ids: &mut [i32],
        vocab: u32,
        step: u64,
    ) -> Result<bool, String> {
        // The first row is the verified anchor. Positions 0 through
        // 30 fit the same adapter for any supported Direct block width.
        if !(2..=32).contains(&ids.len()) || ids.iter().any(|&id| id < 0 || id as u32 >= vocab) {
            return Err("invalid DFusion block or vocabulary".into());
        }
        let mut run = self
            .run
            .as_ref()
            .ok_or("missing DFusion block tap")?
            .lock()
            .unwrap();
        if run.history.ids().last() != Some(&(ids[0] as u32)) || !run.pending.is_empty() {
            return Err("DFusion block and verifier lost alignment".into());
        }
        let collect = run.observation.as_ref().is_some_and(|o| o.collect)
            && self.stride != 0
            && step.is_multiple_of(self.stride as u64);
        let mut history = run.history;
        let mut storage = [0; 31];
        let drafts = &mut storage[..ids.len() - 1];
        for (position, (&input, output)) in ids[1..].iter().zip(drafts.iter_mut()).enumerate() {
            let proposed = input as u32;
            let next = match &run.model {
                Some(model) => model.refine(history, position, proposed)?,
                None => proposed,
            };
            if next >= vocab || next > i32::MAX as u32 {
                return Err("DFusion block correction outside the vocabulary".into());
            }
            if collect {
                let mut row = Row {
                    len: 1,
                    ..Row::default()
                };
                row.ids[0] = proposed;
                run.pending.push(Example {
                    history,
                    row,
                    position: position as u8,
                    target: 0,
                    group: UNCLASSIFIED,
                });
            }
            *output = next as i32;
            history.push(next);
        }
        run.stats.frames += 1;
        let changed = ids[1..] != *drafts;
        if changed {
            ids[1..].copy_from_slice(drafts);
        }
        Ok(changed)
    }

    // TODO(rusty-bends-overhaul): the last verified correction is a valid teacher label. Further proposals have an unverified predecessor.
    pub(crate) fn committed(&self, tokens: &[i32], drafted: usize) {
        self.block_committed(tokens, drafted, tokens.len().saturating_sub(1))
    }
    pub(crate) fn block_committed(&self, tokens: &[i32], drafted: usize, accepted: usize) {
        let Some(cell) = &self.run else { return };
        let mut run = cell.lock().unwrap();
        run.count(drafted, accepted);
        // A block decoder can commit an anchor and only K=0 steps near
        // the context limit. The full-completion fallback must skip that
        // prefix, or it would learn a transition from the end to the start.
        run.observed_tokens = run.observed_tokens.saturating_add(tokens.len());
        let labels = drafted.min(accepted.saturating_add(1)).min(tokens.len());
        run.pending.truncate(labels);
        for (i, &id) in tokens.iter().enumerate() {
            if i < run.pending.len() {
                let group = run.group();
                run.pending[i].group = group;
                run.pending[i].target = id as u32;
            }
            run.observe_token(id);
        }
        if run.publish() {
            run.wake();
        }
    }
}
impl Run {
    #[must_use]
    fn publish(&mut self) -> bool {
        let wake = self
            .observation
            .as_ref()
            .is_some_and(|o| o.ring.push(&self.pending, self.epoch));
        self.pending.clear();
        wake
    }
    fn wake(&self) {
        // The notification survives a race with park(). The worker
        // rechecks its duty deadline after every wake.
        if let Some(consumer) = self
            .observation
            .as_ref()
            .and_then(|o| o.ring.consumer.get())
        {
            consumer.unpark();
        }
    }
    fn count(&mut self, drafted: usize, accepted: usize) {
        if drafted == 0 || self.observation.is_none() {
            return;
        }
        let group = self.group() as usize;
        if group < MAX_GOALS {
            self.stats.proposed[group] = self.stats.proposed[group].saturating_add(drafted as u32);
            self.stats.accepted[group] =
                self.stats.accepted[group].saturating_add(accepted.min(drafted) as u32);
        } else {
            self.stats.unassigned = self.stats.unassigned.saturating_add(drafted as u32);
        }
    }
    fn group(&self) -> u8 {
        let Some(o) = &self.observation else {
            return UNCLASSIFIED;
        };
        if let Some(g) = o.explicit {
            return g;
        }
        let (category, lang) = self.segment.current();
        o.course.most_specific(category, lang, o.task)
    }
    fn observe_token(&mut self, id: i32) {
        if let Some(o) = &self.observation {
            self.segment.feed_token(&o.tokenizer, id);
            self.stats.languages = self.segment.languages;
        }
        self.history.push(id as u32);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::dfusion::{Arguments, Backend};

    fn sample() -> (Tap, Arc<Ring>) {
        sample_with_bytes(10_000)
    }
    fn sample_with_bytes(bytes: usize) -> (Tap, Arc<Ring>) {
        let ring = Arc::new(Ring::new(bytes, false).unwrap());
        ring.set_enabled(true).unwrap();
        let mut a = Arguments::default();
        a.set("--dfusion-file", "test.dfusion".into()).unwrap();
        let course = Arc::new(Curriculum::new(&a.finish().unwrap().unwrap()).unwrap());
        let observation = Observation {
            course,
            ring: ring.clone(),
            tokenizer: Arc::new(crate::tokenizer::test_tokenizer(&[])),
            explicit: Some(0),
            task: 0,
            collect: true,
        };
        (
            Tap::new(None, Some(observation), 3, History::default()),
            ring,
        )
    }
    fn data() -> (Vec<u32>, Vec<u32>, Vec<u32>, Vec<u32>) {
        let cand = (0..CANDIDATES as u32).collect::<Vec<_>>();
        let ids = (0..16).map(|i| i * 16 + 2).collect::<Vec<_>>();
        let mut scores = vec![0; SCORES];
        for row in scores.as_chunks_mut::<TOP>().0 {
            row[2] = 6f32.to_bits()
        }
        let scales = vec![2f32.to_bits(); SCALES];
        (ids, cand, scores, scales)
    }
    #[test]
    fn seed_observations_follow_mixed_output_once_including_the_final_step() {
        let (tap, ring) = sample();
        let mut a = Arguments::default();
        a.set("--dfusion-file", "test.dfusion".into()).unwrap();
        a.set("--dfusion-threshold", "code=80,prose=30".into())
            .unwrap();
        {
            let mut run = tap.run.as_ref().unwrap().lock().unwrap();
            let o = run.observation.as_mut().unwrap();
            o.course = Arc::new(Curriculum::new(&a.finish().unwrap().unwrap()).unwrap());
            o.explicit = None;
            o.task = UNCLASSIFIED;
        }
        let mut ids = b"Here are the details. "
            .iter()
            .map(|b| *b as i32)
            .collect::<Vec<_>>();
        tap.seed_progress(&ids, 3, 1);
        ids.extend(b"```rust\n".iter().map(|b| *b as i32));
        tap.seed_progress(&ids, 3, 2);
        ids.push(b'f' as i32);
        tap.seed_progress(&ids, 3, 3);
        tap.seed_labels(&ids);
        let seen = tap.observed();
        assert_eq!(seen.unassigned, 3);
        assert_eq!(&seen.accepted[..2], &[3, 2]);
        assert_eq!(&seen.proposed[..2], &[3, 3]);
        assert_eq!(seen.languages, 1);
        assert_eq!(ring.len(), ids.len() - 1);
    }
    #[test]
    fn verified_blocks_use_the_current_recipient_unless_explicitly_labelled() {
        let tok = Arc::new(crate::tokenizer::test_tokenizer(&[
            ("<|message|>", true),
            ("<|eom|>", true),
            ("<|start|>", true),
        ]));
        let mut args = Arguments::default();
        args.set("--dfusion-file", "test.dfusion".into()).unwrap();
        args.set("--dfusion-threshold", "code=80,reasoning=40,tool=30".into())
            .unwrap();
        let course = Arc::new(Curriculum::new(&args.finish().unwrap().unwrap()).unwrap());
        let code = course.group("code");
        for explicit in [None, Some(code)] {
            let (tap, _) = sample();
            {
                let mut run = tap.run.as_ref().unwrap().lock().unwrap();
                let o = run.observation.as_mut().unwrap();
                o.course = course.clone();
                o.tokenizer = tok.clone();
                o.task = code;
                o.explicit = explicit;
            }
            let mut ids = tok.encode(" to=self<|message|>", true);
            tap.seed_progress(&ids, 0, 0);
            ids.extend(tok.encode("plan<|eom|><|start|>assistant to=lookup<|message|>", true));
            tap.seed_progress(&ids, 7, 2);
            ids.extend(tok.encode(
                "{}<|eom|><|start|>assistant to=user<|message|>fn f() ",
                true,
            ));
            tap.seed_progress(&ids, 7, 3);
            ids.extend(tok.encode("{}", true));
            tap.seed_progress(&ids, 7, 1);
            let stats = tap.observed();
            let expected = if explicit.is_some() {
                [6, 0, 0]
            } else {
                [1, 2, 3]
            };
            assert_eq!(&stats.accepted[..3], &expected);
            assert_eq!(stats.proposed.iter().sum::<u32>(), 21);
        }
    }
    #[test]
    fn correction_is_the_last_teacher_example() {
        let (tap, ring) = sample();
        let (mut ids, cand, scores, scales) = data();
        let original = ids.clone();
        assert!(tap.wants(0) && !tap.wants(1) && tap.wants(3));
        tap.committed(&[2], 0);
        tap.lattice(&mut ids, &cand, &scores, &scales, 300, 0)
            .unwrap();
        assert_eq!(ids, original);
        tap.committed(&[18, 34, 57], 7);
        let examples = ring.pop(100);
        assert_eq!(examples.len(), 3);
        assert_eq!(examples[2].target, 57);
        assert_eq!(examples[2].history.ids(), [2, 18, 34]);
        assert_eq!(examples[2].row.scores[2], 3.);
        assert_eq!(tap.observed().proposed[0], 7);
        assert_eq!(tap.observed().accepted[0], 2);
        assert_eq!(ring.len(), 0);
        ids[0] = 57;
        tap.lattice(&mut ids, &cand, &scores, &scales, 300, 3)
            .unwrap();
        tap.committed(&[18, 34, 50, 66, 82, 98, 114, 222], 7);
        assert_eq!(ring.len(), 7); // The target bonus has no proposed row.
        assert_eq!(tap.observed().accepted[0], 9);
    }
    #[test]
    fn block_fallback_never_replays_the_anchor_or_past_commits() {
        let (tap, ring) = sample();
        tap.block_committed(&[10], 0, 0);
        tap.seed_labels(&[10]);
        assert_eq!(ring.len(), 0);
        tap.block_committed(&[11], 0, 0);
        tap.seed_labels(&[10, 11, 12]);
        let examples = ring.pop(10);
        assert_eq!(examples.len(), 1);
        assert_eq!(examples[0].history.ids(), [10, 11]);
        assert_eq!(examples[0].target, 12);
        tap.seed_labels(&[10, 11, 12]);
        assert_eq!(ring.len(), 0);
    }
    #[test]
    fn observation_does_not_duplicate_a_short_seed_prefix() {
        let (tap, _) = sample();
        let mut head = Model::new(Backend::Seed, 4).unwrap();
        for (seq, target) in [(&[1, 2, 1, 2][..], 3), (&[1, 2][..], 4), (&[1, 2][..], 4)] {
            let mut history = History::default();
            for &token in seq {
                history.push(token);
            }
            head.learn(
                &Example {
                    history,
                    row: Row::default(),
                    target,
                    position: 0,
                    group: 0,
                },
                0.003,
            )
            .unwrap();
        }
        let head = Arc::new(head);
        let observer = tap.run.as_ref().unwrap().lock().unwrap().observation.take();
        let tap = Tap::new(Some(head.clone()), observer, 0, History::default());
        let frozen = Tap::new(Some(head), None, 0, History::default());
        let seq = [1, 2];
        tap.seed_progress(&seq, 1, 0);
        let expected = frozen.seed_chain(&seq, 2).unwrap();
        assert_eq!(expected, [2, 4]);
        assert_eq!(frozen.seed_chain(&[1, 2, 1, 2], 2).unwrap(), [2, 3]);
        assert_eq!(tap.seed_chain(&seq, 2).unwrap(), expected);
    }
    #[test]
    fn verified_block_teaches_alternatives_without_rewriting_the_original() {
        let (tap, ring) = sample();
        tap.block_committed(&[10], 0, 0);
        let base = [10, 20, 30, 40, 50, 60, 70, 80];
        let mut ids = base;
        assert!(!tap.block_proposals(&mut ids, 100, 0).unwrap());
        assert_eq!(ids, base);
        assert!(tap.block_proposals(&mut ids, 100, 1).is_err());
        tap.block_committed(&[20, 30, 41], 7, 2);
        let samples = ring.pop(10);
        assert_eq!(samples.len(), 3);
        let ex = &samples[2];
        assert_eq!((ex.row.len, ex.row.ids[0], ex.target), (1, 40, 41));
        assert_eq!(ex.history.ids(), [10, 20, 30]);
        let mut model = Model::new(Backend::DFlash2, 8).unwrap();
        assert_eq!(model.refine(ex.history, 2, 40).unwrap(), 40);
        model.learn(ex, 0.003).unwrap();
        assert_eq!(model.refine(ex.history, 2, 40).unwrap(), 40);
        for _ in 0..24 {
            model.learn(ex, 0.003).unwrap();
        }
        let deployed = Tap::new(Some(Arc::new(model)), None, 0, History::default());
        deployed.block_committed(&[10], 0, 0);
        assert!(deployed.block_proposals(&mut ids, 100, 0).unwrap());
        assert_eq!(&ids[..4], &[10, 20, 30, 41]);
        assert!(deployed.block_proposals(&mut ids[..1], 100, 1).is_err());
        ids[0] = 17;
        assert!(deployed.block_proposals(&mut ids, 100, 1).is_err());
        ids[0] = 10;
        ids[7] = -1;
        assert!(deployed.block_proposals(&mut ids, 100, 1).is_err());
        ids[7] = 100;
        assert!(deployed.block_proposals(&mut ids, 100, 1).is_err());
    }
    #[test]
    fn adaptive_blocks_never_label_unverified_suffixes() {
        let (tap, ring) = sample();
        tap.block_committed(&[9], 0, 0);
        for (i, n) in [2, 4, 8, 16, 32].into_iter().enumerate() {
            let anchor = 9 + i as i32;
            let mut block = vec![4; n];
            block[0] = anchor;
            assert!(!tap.block_proposals(&mut block, 100, 0).unwrap());
            assert_eq!(block[0], anchor);
            tap.block_committed(&[anchor + 1], n - 1, 0);
            let labels = ring.pop(32);
            assert_eq!(labels.len(), 1);
            assert_eq!(labels[0].target, (anchor + 1) as u32);
            assert_eq!(labels[0].history.ids().last(), Some(&(anchor as u32)));
        }
        assert!(tap.block_proposals(&mut [14; 33], 100, 0).is_err());
        assert!(tap.block_proposals(&mut [], 100, 0).is_err());
    }
    #[test]
    fn checked_shape_and_anchor_precede_any_change() {
        let tap = Tap::new(
            Some(Arc::new(Model::new(Backend::DSpine, 4).unwrap())),
            None,
            0,
            History::default(),
        );
        let (mut ids, mut cand, scores, scales) = data();
        assert!(tap
            .lattice(&mut ids, &cand, &scores, &scales, 300, 0)
            .is_err());
        tap.committed(&[2], 0);
        assert!(tap
            .lattice(&mut ids, &cand, &scores, &scales[..1], 300, 0)
            .is_err());
        cand[50] = 300;
        assert!(tap
            .lattice(&mut ids, &cand, &scores, &scales, 300, 0)
            .is_err());
        cand[50] = 50;
        ids[1..].fill(0);
        tap.lattice(&mut ids, &cand, &scores, &scales, 300, 0)
            .unwrap();
        assert_eq!(ids, data().0);
        assert_eq!(tap.observed().frames, 1);
    }
    #[test]
    fn deferred_capture_and_epochs_cannot_replay_a_previous_request() {
        let (tap, ring) = sample();
        let tap = tap.with_limit(1000);
        assert!(tap.due(0));
        tap.charge(Duration::from_secs(1));
        assert!(tap.wants(3) && !tap.due(3));
        ring.invalidate();
        tap.seed_labels(&[1, 2, 3]);
        assert_eq!(ring.len(), 0);
    }
    #[test]
    fn long_seed_tail_keeps_each_history_and_skips_already_verified_tokens() {
        let ids = (0..4291).map(|i| 32 + i % 80).collect::<Vec<i32>>();
        let (tap, ring) = sample_with_bytes(ids.len() * std::mem::size_of::<Example>());
        tap.seed_progress(&ids[..3], 2, 1);
        tap.seed_labels(&ids);
        tap.seed_labels(&ids);
        let labels = ring.pop(ids.len());
        assert_eq!(labels.len(), ids.len() - 1);
        for (pair, label) in ids.windows(2).zip(labels) {
            assert_eq!(label.history.ids().last(), Some(&(pair[0] as u32)));
            assert_eq!(label.target, pair[1] as u32);
        }
        assert_eq!(ring.dropped.load(Ordering::Acquire), 0);
    }
    #[test]
    fn busy_queue_never_blocks_a_live_verifier_or_replays_lost_chunks() {
        let (tap, ring) = sample();
        let busy = ring.items.lock().unwrap();
        tap.seed_labels(&[1; 192]);
        drop(busy);
        assert_eq!(ring.dropped.load(Ordering::Acquire), 191);
        tap.seed_labels(&[1; 193]);
        assert_eq!(ring.len(), 1);
    }
    #[test]
    fn bounded_queue_drops_oldest_and_ignores_pushes_after_pause() {
        for teacher_only in [false, true] {
            let ring = Ring::new(2 * std::mem::size_of::<Example>(), teacher_only).unwrap();
            let push = |target| {
                ring.push(
                    &[Example {
                        history: History::default(),
                        position: 0,
                        row: Row::default(),
                        target,
                        group: 0,
                    }],
                    0,
                )
            };
            assert!(!push(0));
            assert_eq!(ring.len(), 0);
            ring.set_enabled(true).unwrap();
            for i in 1..=3 {
                assert_eq!(push(i), i == 1);
            }
            assert_eq!(ring.dropped.load(Ordering::Acquire), 1);
            assert_eq!(ring.pop(1)[0].target, 2);
            ring.set_enabled(false).unwrap();
            assert_eq!(ring.items.lock().unwrap().capacity(), 0);
            ring.set_enabled(true).unwrap();
            assert!(ring.items.lock().unwrap().capacity() >= 2);
            assert!(!push(4)); // stale epoch, even after reactivation
            assert_eq!(ring.len(), 0);
        }
    }
}
