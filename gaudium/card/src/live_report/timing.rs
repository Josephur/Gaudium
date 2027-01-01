//! Where the time of a live record's publication goes: its parts, the wait for a CPU, the wait of
//! forced updates and the age of the record that a new one replaces.
//!
//! All of it runs on the writer thread. The engine's calls add one clock read, and only for the first
//! forced update that no record holds yet.

use std::fmt::Write as _;
use std::fs;
use std::time::{Duration, Instant};

/// A publication slower than this counts as slow in the writer's closing line.
pub(super) const SLOW_WRITE: Duration = Duration::from_millis(20);

/// The parts of one publication, in the order they run.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum Part {
    /// Reading this process's memory use from `/proc`.
    HostMemory,
    /// Waiting for the engine to release the reporter's state.
    State,
    /// Writing the JSON text and the holder's lines in memory.
    Text,
    /// Creating the record's temporary file.
    Create,
    /// Writing the text into it.
    Write,
    /// Renaming it over the record, and closing it.
    Rename,
    /// All of the job's own copy of the record.
    JobCopy,
    /// The note in the card lock's holder record.
    Holder,
    /// The file with the device memory in use.
    DeviceMemory,
}

const NAMES: [&str; 9] = [
    "host memory", "state lock", "text", "create", "write", "rename", "job copy", "holder note",
    "device memory file",
];

/// The time of one publication by part.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub(super) struct Split {
    parts: [Duration; NAMES.len()],
    /// The part of it the thread was ready to run and had no CPU. `None`: the kernel does not say.
    pub(super) cpu_wait: Option<Duration>,
}

impl Split {
    pub(super) fn total(&self) -> Duration {
        self.parts.iter().sum()
    }

    #[cfg(test)]
    pub(super) fn of(&self, part: Part) -> Duration {
        self.parts[part as usize]
    }

    fn add(&mut self, other: &Split) {
        for (sum, part) in self.parts.iter_mut().zip(other.parts) {
            *sum += part;
        }
        self.cpu_wait = match (self.cpu_wait, other.cpu_wait) {
            (a, None) => a,
            (a, Some(b)) => Some(a.unwrap_or_default() + b),
        };
    }

    /// The parts of at least 0.1 ms, longest first, and the wait for a CPU.
    fn text(&self) -> String {
        let mut order: Vec<usize> = (0..NAMES.len())
            .filter(|&i| self.parts[i] >= Duration::from_micros(100))
            .collect();
        order.sort_by_key(|&i| std::cmp::Reverse(self.parts[i]));
        let mut out = String::new();
        for i in order {
            let _ = write!(out, "{} {:.1}, ", NAMES[i], ms(self.parts[i]));
        }
        match self.cpu_wait {
            Some(wait) => { let _ = write!(out, "waiting for a CPU {:.1} ms", ms(wait)); }
            None => out.push_str("wait for a CPU unknown"),
        }
        out
    }
}

/// Measures one publication: [`Laps::lap`] gives the time since the previous call to a part.
pub(super) struct Laps {
    split: Split,
    last: Instant,
    cpu_wait: Option<Duration>,
}

impl Laps {
    pub(super) fn start() -> Self {
        let cpu_wait = cpu_wait();
        Self { split: Split::default(), last: Instant::now(), cpu_wait }
    }

    pub(super) fn lap(&mut self, part: Part) {
        let now = Instant::now();
        self.split.parts[part as usize] += now - self.last;
        self.last = now;
    }

    pub(super) fn end(mut self) -> Split {
        self.split.cpu_wait = self.cpu_wait.zip(cpu_wait()).map(|(a, b)| b.saturating_sub(a));
        self.split
    }
}

/// How long this thread has been ready to run without a CPU, since it started.
fn cpu_wait() -> Option<Duration> {
    let text = fs::read_to_string("/proc/thread-self/schedstat").ok()?;
    text.split_whitespace().nth(1)?.parse().ok().map(Duration::from_nanos)
}

/// What a writer did, for its closing line.
#[derive(Debug, Default, Clone)]
pub(super) struct Tally {
    pub(super) publications: u64,
    pub(super) slow: u64,
    slow_sum: Split,
    /// The longest publication, with the wall clock of its record.
    pub(super) longest: Option<(Split, f64)>,
    pub(super) forced: u64,
    forced_sum: Duration,
    pub(super) forced_longest: Duration,
    /// The longest an idle writer took to run after a forced update was asked for.
    pub(super) wake_longest: Duration,
    /// When the newest record in place was read from the state.
    newest: Option<Instant>,
    /// The oldest a record was when a newer one replaced it.
    pub(super) oldest: Duration,
}

impl Tally {
    /// A writer that had nothing to do since `idle` ran at `now` for an update asked for at `asked`.
    /// (an update that came while it wrote waited for that publication, not for the wake-up)
    pub(super) fn woken(&mut self, idle: Instant, asked: Instant, now: Instant) {
        self.wake_longest = self.wake_longest.max(now.saturating_duration_since(asked.max(idle)));
    }

    /// One publication took `split`; `ts` is the wall clock in its record.
    pub(super) fn published(&mut self, split: Split, ts: f64) {
        self.publications += 1;
        if split.total() > SLOW_WRITE {
            self.slow += 1;
            self.slow_sum.add(&split);
        }
        if self.longest.is_none_or(|(l, _)| split.total() > l.total()) {
            self.longest = Some((split, ts));
        }
    }

    /// A record read from the state at `read` took its place at `placed`. `asked`: when the first
    /// forced update in it was asked for.
    pub(super) fn placed(&mut self, read: Instant, placed: Instant, asked: Option<Instant>) {
        if let Some(asked) = asked {
            let waited = placed.saturating_duration_since(asked);
            self.forced += 1;
            self.forced_sum += waited;
            self.forced_longest = self.forced_longest.max(waited);
        }
        if let Some(before) = self.newest.replace(read) {
            self.oldest = self.oldest.max(placed.saturating_duration_since(before));
        }
    }

    /// Whether anything waited long enough to be told: a publication, a forced update or a wake-up.
    pub(super) fn late(&self) -> bool {
        self.slow > 0 || self.forced_longest > SLOW_WRITE || self.wake_longest > SLOW_WRITE
    }

    pub(super) fn text(&self) -> String {
        let mut out = format!(
            "{} of {} publications over {} ms", self.slow, self.publications, SLOW_WRITE.as_millis(),
        );
        if self.slow > 0 {
            let _ = write!(out, " (sum {:.1} ms: {})", ms(self.slow_sum.total()), self.slow_sum.text());
        }
        if let Some((split, ts)) = &self.longest {
            let _ = write!(out, ", longest {:.1} ms at {ts:.3} ({})", ms(split.total()), split.text());
        }
        if self.forced > 0 {
            let mean = ms(self.forced_sum) / self.forced as f64;
            let _ = write!(out, ", forced updates in place after {mean:.1} ms on average and {:.1} ms at most \
                (writer awake after {:.1} ms at most)", ms(self.forced_longest), ms(self.wake_longest));
        }
        let _ = write!(out, ", oldest record replaced {:.1} ms", ms(self.oldest));
        out
    }
}

pub(super) fn ms(d: Duration) -> f64 {
    d.as_secs_f64() * 1e3
}

#[cfg(test)]
mod tests {
    use super::*;

    fn split(rename: u64, holder: u64, cpu_wait: Option<u64>) -> Split {
        let mut s = Split { cpu_wait: cpu_wait.map(Duration::from_millis), ..Split::default() };
        s.parts[Part::Rename as usize] = Duration::from_millis(rename);
        s.parts[Part::Holder as usize] = Duration::from_millis(holder);
        s
    }

    #[test]
    fn the_closing_line_names_the_parts_of_slow_publications() {
        let mut t = Tally::default();
        t.published(split(1, 0, Some(0)), 10.0);
        t.published(split(20, 0, Some(0)), 11.0); // the limit itself is not slow
        assert_eq!((t.publications, t.slow), (2, 0));
        t.published(split(150, 5, Some(3)), 12.0);
        t.published(split(2, 40, None), 13.0);
        assert_eq!((t.publications, t.slow), (4, 2));
        let text = t.text();
        assert!(text.starts_with("2 of 4 publications over 20 ms (sum 197.0 ms: rename 152.0, holder note 45.0, \
            waiting for a CPU 3.0 ms), longest 155.0 ms at 12.000 (rename 150.0, holder note 5.0, \
            waiting for a CPU 3.0 ms)"), "{text}");
        assert!(!text.contains("forced"), "{text}");
    }

    #[test]
    fn a_forced_update_and_a_record_are_timed_until_a_newer_record_is_in_place() {
        let start = Instant::now();
        let at = |ms: u64| start + Duration::from_millis(ms);
        let mut t = Tally::default();
        t.woken(at(0), at(0), at(1));
        t.placed(at(1), at(2), Some(at(0)));
        t.placed(at(1001), at(1002), None); // the heartbeat
        t.woken(at(1193), at(1100), at(1200)); // it wrote until 1193
        t.placed(at(1200), at(1430), Some(at(1100)));
        assert_eq!(t.wake_longest, Duration::from_millis(7));
        assert_eq!(t.forced_longest, Duration::from_millis(330));
        assert_eq!(t.oldest, Duration::from_millis(1001));
        assert!(t.text().ends_with(
            "forced updates in place after 166.0 ms on average and 330.0 ms at most \
             (writer awake after 7.0 ms at most), oldest record replaced 1001.0 ms"
        ), "{}", t.text());
    }
}
