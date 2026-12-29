//! A watchdog over long-term pins of host memory (`synHostMap`).
//!
//! A pin of host memory for the device is a long-term page pin in the kernel. A page the kernel
//! may want to move (one in a movable or CMA-typed pageblock) is migrated before it is pinned,
//! and under memory pressure that migration can take minutes or never end: the calling thread
//! then sits uninterruptibly inside `synHostMap`, with no error and no output. The engine pins
//! memory before it touches it and in pieces of about 1 GiB (`engine/moe_slots.rs`,
//! `synapse/xfer.rs`), which avoids most of that migration, but a pin can still stall.
//!
//! This module makes such a stall visible. Every pin of one extent runs under [`Watch`]: a
//! thread checks it twice a second, and once it has taken longer than its deadline
//! (`GAUDIUM_PIN_STALL_S` seconds per started GiB of the extent, default 60) it prints a
//! `[pin] STALL` line with the host's memory figures, and again at every further deadline. It
//! does not stop the process: a thread inside the kernel's pin cannot be interrupted, and a
//! process that exits while other threads have launches queued can reset the card. The person
//! or tool watching the log decides. A region of at least 1 GiB, or one with a slow extent,
//! also gets one `[pin]` line when it is pinned: extents, time, the slowest extent and the pages
//! the kernel migrated host-wide meanwhile.

use std::sync::{Arc, Condvar, Mutex};
use std::time::{Duration, Instant};

const GIB: u64 = 1 << 30;

/// Default deadline per started GiB of an extent, in seconds.
pub const DEFAULT_STALL_S_PER_GIB: f64 = 60.0;

/// An extent slower than this gets its region a `[pin]` line whatever the region's size.
const SLOW_EXTENT: Duration = Duration::from_secs(1);

/// The deadline of one extent's pin: `per_gib` seconds per started GiB (at least one GiB, and
/// `per_gib` at least one second).
pub fn deadline(bytes: u64, per_gib: f64) -> Duration {
    let gib = bytes.div_ceil(GIB).max(1);
    let per = if per_gib.is_finite() { per_gib.max(1.0) } else { DEFAULT_STALL_S_PER_GIB };
    Duration::from_secs_f64(per * gib as f64)
}

/// `GAUDIUM_PIN_STALL_S` as a number of seconds per GiB; unset, empty or not a positive number:
/// the default.
pub fn per_gib_from(value: Option<&str>) -> f64 {
    value
        .and_then(|v| v.trim().parse::<f64>().ok())
        .filter(|v| v.is_finite() && *v > 0.0)
        .unwrap_or(DEFAULT_STALL_S_PER_GIB)
}

fn per_gib() -> f64 {
    per_gib_from(std::env::var("GAUDIUM_PIN_STALL_S").ok().as_deref())
}

/// One value of `/proc/vmstat` (host-wide counters).
fn vmstat(key: &str) -> Option<i64> {
    let text = std::fs::read_to_string("/proc/vmstat").ok()?;
    vmstat_value(&text, key)
}

fn vmstat_value(text: &str, key: &str) -> Option<i64> {
    text.lines().find_map(|l| {
        let mut it = l.split_whitespace();
        (it.next()? == key).then(|| it.next()?.parse().ok())?
    })
}

/// A `kB` value of a `/proc` status-style text (`MemFree:   123 kB`), in GB.
fn kb_field_gb(text: &str, key: &str) -> Option<f64> {
    text.lines().find_map(|l| {
        let rest = l.strip_prefix(key)?.strip_prefix(':')?;
        let kb: f64 = rest.split_whitespace().next()?.parse().ok()?;
        Some(kb * 1024.0 / 1e9)
    })
}

/// The host's memory figures for a pin report.
pub fn host_memory_text() -> String {
    let mem = std::fs::read_to_string("/proc/meminfo").unwrap_or_default();
    let me = std::fs::read_to_string("/proc/self/status").unwrap_or_default();
    let gb = |t: &str, k: &str| kb_field_gb(t, k).map_or("?".into(), |v| format!("{v:.1}"));
    let n = |v: Option<i64>| v.map_or("?".into(), |v| v.to_string());
    format!(
        "host memory {} GB, free {} GB, available {} GB; free CMA pages {}; pages migrated so far {}; \
         this process RSS {} GB (anon {}, file {})",
        gb(&mem, "MemTotal"),
        gb(&mem, "MemFree"),
        gb(&mem, "MemAvailable"),
        n(vmstat("nr_free_cma")),
        n(vmstat("pgmigrate_success")),
        gb(&me, "VmRSS"),
        gb(&me, "RssAnon"),
        gb(&me, "RssFile"),
    )
}

/// The extent being pinned now.
#[derive(Clone, Copy)]
struct Current {
    index: usize,
    count: usize,
    bytes: u64,
    started: Instant,
    migrated0: Option<i64>,
    /// Deadlines already reported for this extent.
    reported: u32,
}

#[derive(Default)]
struct Shared {
    current: Option<Current>,
    quit: bool,
}

/// The watchdog of the pins of one region (one call that maps a list of extents).
pub struct Watch {
    what: String,
    shared: Arc<(Mutex<Shared>, Condvar)>,
    thread: Option<std::thread::JoinHandle<()>>,
    per_gib: f64,
    region_started: Instant,
    migrated0: Option<i64>,
    slowest: Duration,
    pinned: u64,
    extents: usize,
    /// Stall reports of the last extent pinned.
    last_reported: u32,
}

impl Watch {
    /// Starts watching the pins of the region `what`.
    pub fn new(what: &str) -> Self {
        Self::with_per_gib(what, per_gib())
    }

    /// [`Self::new`] with the deadline's seconds per GiB given.
    fn with_per_gib(what: &str, per_gib: f64) -> Self {
        let shared = Arc::new((Mutex::new(Shared::default()), Condvar::new()));
        let thread = {
            let shared = Arc::clone(&shared);
            let what = what.to_string();
            gaudium_base::threads::spawn_os(
                std::thread::Builder::new().name("gaudium-pin-watch".into()),
                move || watch_loop(&what, &shared, per_gib),
            )
            .ok()
        };
        Self {
            what: what.to_string(),
            shared,
            thread,
            per_gib,
            region_started: Instant::now(),
            migrated0: vmstat("pgmigrate_success"),
            slowest: Duration::ZERO,
            pinned: 0,
            extents: 0,
            last_reported: 0,
        }
    }

    /// Runs the pin of extent `index` of `count` (`bytes` long) under the watch.
    pub fn pin<T>(&mut self, index: usize, count: usize, bytes: u64, f: impl FnOnce() -> T) -> T {
        let started = Instant::now();
        {
            let mut s = self.shared.0.lock().unwrap();
            s.current = Some(Current {
                index,
                count,
                bytes,
                started,
                migrated0: vmstat("pgmigrate_success"),
                reported: 0,
            });
        }
        self.shared.1.notify_all();
        let out = f();
        let took = started.elapsed();
        let reported = {
            let mut s = self.shared.0.lock().unwrap();
            s.current.take().map_or(0, |c| c.reported)
        };
        if reported > 0 {
            eprintln!(
                "[pin] {}: extent {} of {} ({:.2} GB) returned after {:.0} s",
                self.what,
                index + 1,
                count,
                bytes as f64 / 1e9,
                took.as_secs_f64()
            );
        }
        self.last_reported = reported;
        self.slowest = self.slowest.max(took);
        self.pinned += bytes;
        self.extents += 1;
        out
    }

    /// The `[pin]` line of the region, when it is worth one: at least 1 GiB, or a slow extent.
    fn summary(&self) -> Option<String> {
        if self.pinned < GIB && self.slowest < SLOW_EXTENT {
            return None;
        }
        let migrated = match (self.migrated0, vmstat("pgmigrate_success")) {
            (Some(a), Some(b)) => (b - a).to_string(),
            _ => "?".into(),
        };
        Some(format!(
            "[pin] {}: {:.2} GB in {} extents pinned in {:.0} ms (slowest extent {:.0} ms, deadline {:.0} s per GiB); \
             {} pages migrated host-wide meanwhile",
            self.what,
            self.pinned as f64 / 1e9,
            self.extents,
            self.region_started.elapsed().as_secs_f64() * 1e3,
            self.slowest.as_secs_f64() * 1e3,
            self.per_gib,
            migrated
        ))
    }
}

impl Drop for Watch {
    fn drop(&mut self) {
        self.shared.0.lock().unwrap().quit = true;
        self.shared.1.notify_all();
        if let Some(t) = self.thread.take() {
            let _ = t.join();
        }
        if let Some(line) = self.summary() {
            eprintln!("{line}");
        }
    }
}

fn watch_loop(what: &str, shared: &(Mutex<Shared>, Condvar), per_gib: f64) {
    let (lock, cv) = shared;
    let mut s = lock.lock().unwrap();
    loop {
        if s.quit {
            return;
        }
        s = cv.wait_timeout(s, Duration::from_millis(500)).unwrap().0;
        let Some(c) = s.current.as_mut() else { continue };
        let limit = deadline(c.bytes, per_gib);
        let el = c.started.elapsed();
        if el < limit * (c.reported + 1) {
            continue;
        }
        c.reported += 1;
        let c = *c;
        drop(s);
        let migrated = match (c.migrated0, vmstat("pgmigrate_success")) {
            (Some(a), Some(b)) => (b - a).to_string(),
            _ => "?".into(),
        };
        eprintln!(
            "[pin] STALL: synHostMap of {what}, extent {} of {} ({:.2} GB), has not returned after {:.0} s \
             (deadline {:.0} s: GAUDIUM_PIN_STALL_S {} s per started GiB): the kernel is still pinning it \
             ({migrated} pages migrated host-wide since this pin began; a long-term pin migrates pages out of \
             movable and CMA-typed pageblocks first); {}. The engine does not stop itself: a pin inside the \
             kernel cannot be interrupted",
            c.index + 1,
            c.count,
            c.bytes as f64 / 1e9,
            el.as_secs_f64(),
            limit.as_secs_f64(),
            per_gib,
            host_memory_text()
        );
        s = lock.lock().unwrap();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_deadline_counts_started_gib() {
        assert_eq!(deadline(0, 60.0), Duration::from_secs(60));
        assert_eq!(deadline(1, 60.0), Duration::from_secs(60));
        assert_eq!(deadline(GIB, 60.0), Duration::from_secs(60));
        assert_eq!(deadline(GIB + 1, 60.0), Duration::from_secs(120));
        assert_eq!(deadline(3 * GIB / 2, 10.0), Duration::from_secs(20));
        // never below one second per GiB
        assert_eq!(deadline(2 * GIB, 0.1), Duration::from_secs(2));
    }

    #[test]
    fn the_variable_is_seconds_per_gib_or_the_default() {
        assert_eq!(per_gib_from(None), 60.0);
        assert_eq!(per_gib_from(Some("")), 60.0);
        assert_eq!(per_gib_from(Some("abc")), 60.0);
        assert_eq!(per_gib_from(Some("-5")), 60.0);
        assert_eq!(per_gib_from(Some("0")), 60.0);
        assert_eq!(per_gib_from(Some(" 30 ")), 30.0);
        assert_eq!(per_gib_from(Some("2.5")), 2.5);
    }

    #[test]
    fn proc_texts_are_read() {
        let vm = "nr_free_pages 12\nnr_free_cma 345\npgmigrate_success 9\n";
        assert_eq!(vmstat_value(vm, "nr_free_cma"), Some(345));
        assert_eq!(vmstat_value(vm, "pgmigrate_success"), Some(9));
        assert_eq!(vmstat_value(vm, "nr_free"), None);
        let mem = "MemTotal:       1000000 kB\nMemFree:          500 kB\n";
        assert!((kb_field_gb(mem, "MemTotal").unwrap() - 1.024).abs() < 1e-9);
        assert_eq!(kb_field_gb(mem, "MemAvail"), None);
    }

    #[test]
    fn a_watched_pin_returns_its_value_and_counts_the_region() {
        let mut w = Watch::new("a test buffer");
        assert_eq!(w.pin(0, 2, 10, || 7), 7);
        assert_eq!(w.pin(1, 2, 20, || "x"), "x");
        assert_eq!((w.pinned, w.extents), (30, 2));
        // a small, fast region gets no line
        assert!(w.summary().is_none());
        w.pinned = GIB;
        assert!(w.summary().unwrap().contains("in 2 extents"));
    }

    #[test]
    fn a_pin_past_its_deadline_is_reported_and_left_to_finish() {
        // deadline 1 s (1 s per GiB, one GiB): a pin of 1.7 s is reported once and still returns
        let mut w = Watch::with_per_gib("a slow test buffer", 1.0);
        let v = w.pin(0, 1, 4096, || {
            std::thread::sleep(Duration::from_millis(1700));
            42
        });
        assert_eq!(v, 42);
        assert_eq!(w.last_reported, 1);
        // a slow extent makes the region worth a line
        assert!(w.summary().is_some());
        // a fast one is not reported
        w.pin(0, 1, 4096, || ());
        assert_eq!(w.last_reported, 0);
    }
}
