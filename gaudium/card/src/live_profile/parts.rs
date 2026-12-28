//! Where the time of a step goes: the parts a thread marks while it works.
use super::*;

/// Where the time of a decode step goes, on the host clock.
#[derive(Debug, Default)]
pub(super) struct Parts {
    /// The running part, and since when.
    pub(super) now: Option<(Phase, Instant)>,
    pub(super) spent: [Duration; 4],
    pub(super) marked: bool,
}

thread_local! {
    /// The step this thread runs. The thread that runs a card also reports its steps, so an
    /// engine marks what it works on without handing the reporter to every part of itself.
    static PARTS: RefCell<Parts> = RefCell::default();
}

/// This thread works on `part` of its step from now on.
pub fn part(part: Phase) {
    PARTS.with_borrow_mut(|p| p.mark(part, Instant::now()));
}

/// Does `work` as `part` of the step, then goes on with what this thread worked on before.
pub fn during<R>(part: Phase, work: impl FnOnce() -> R) -> R {
    let before = PARTS.with_borrow(|p| p.now.map_or(Phase::Other, |(before, _)| before));
    self::part(part);
    let done = work();
    self::part(before);
    done
}

/// `time` of what this thread marked as `from` was spent on `to`: two parts of one submission.
pub fn split(from: Phase, to: Phase, time: Duration) {
    PARTS.with_borrow_mut(|p| p.split(from, to, time, Instant::now()));
}

/// This thread's steps begin now.
pub fn begin_steps() {
    PARTS.set(Parts { now: Some((Phase::Other, Instant::now())), ..Parts::default() });
}

/// Whether this thread marked anything of the step it runs.
pub fn marked() -> bool {
    PARTS.with_borrow(|p| p.marked)
}

/// This thread's step ends now: its split in ms, unless nothing of it was marked.
pub fn end_step() -> Option<[f64; 4]> {
    PARTS.with_borrow_mut(|p| p.step(Instant::now()))
}

impl Parts {
    pub(super) fn mark(&mut self, part: Phase, t: Instant) {
        if let Some((p, since)) = self.now {
            self.spent[p as usize] += t.saturating_duration_since(since);
            self.now = Some((part, t));
            self.marked = true;
        }
    }

    // TODO(rusty-bends-overhaul): moving time between parts keeps their sum.
    pub(super) fn split(&mut self, from: Phase, to: Phase, time: Duration, t: Instant) {
        if let Some((p, _)) = self.now {
            self.mark(p, t);
        }
        let time = time.min(self.spent[from as usize]);
        self.spent[from as usize] -= time;
        self.spent[to as usize] += time;
    }

    // TODO(rusty-bends-overhaul): the parts of a step add up to the time since the step before.
    pub(super) fn step(&mut self, t: Instant) -> Option<[f64; 4]> {
        let marked = self.marked;
        self.mark(Phase::Other, t);
        self.marked = false;
        let spent = std::mem::take(&mut self.spent);
        marked.then(|| spent.map(|s| s.as_secs_f64() * 1e3))
    }
}
