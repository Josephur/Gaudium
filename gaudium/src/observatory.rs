//! The bounded, process-local Direct observation stream. An owner publishes
//! complete records. Neither readers nor export requests can touch the card.
mod report;
use crate::nic::options;
pub use report::report_file;
use std::{
    collections::VecDeque,
    fs::OpenOptions,
    io::{Read, Seek, SeekFrom, Write},
    os::unix::fs::OpenOptionsExt,
    path::PathBuf,
    sync::{
        atomic::{AtomicBool, AtomicU64, Ordering},
        Arc, Mutex, OnceLock,
    },
    time::{SystemTime, UNIX_EPOCH},
};

pub(crate) const SCHEMA: &str = "gaudium.observatory.v1";
/// Records kept: some seconds of the steps of several lanes, each of which writes its own.
const CAPACITY: usize = 1024;
const MAX_RECORD: usize = 48 * 1024;
/// How long a `/gaudium/observatory` poll keeps card-side observatory copies active (10 seconds).
const WATCH_WINDOW_MS: u64 = 10_000;
/// Minimum interval between worker reads of the shared watch-timestamp file.
const WATCH_READ_INTERVAL_MS: u64 = 50;
/// Minimum interval between parent writes to the shared watch-timestamp file.
const WATCH_WRITE_INTERVAL_MS: u64 = 500;

static LOCAL_WATCH_MS: AtomicU64 = AtomicU64::new(0);
static LAST_WATCH_WRITE_MS: AtomicU64 = AtomicU64::new(0);
static LAST_WATCH_READ_MS: AtomicU64 = AtomicU64::new(0);
static OWNS_WATCH_FILE: AtomicBool = AtomicBool::new(false);

fn watch_slot() -> &'static Mutex<Option<PathBuf>> {
    static SLOT: OnceLock<Mutex<Option<PathBuf>>> = OnceLock::new();
    SLOT.get_or_init(|| Mutex::new(None))
}

fn now_ms() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_millis() as u64
}

fn write_watch_file(path: &PathBuf, ts: u64, create_new: bool) -> bool {
    let mut opts = OpenOptions::new();
    opts.write(true).mode(0o600);
    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    opts.custom_flags(0o400_000); // O_NOFOLLOW
    if create_new {
        opts.create_new(true);
    } else {
        opts.create(true);
    }
    match opts.open(path) {
        Ok(mut file) => {
            let _ = file.seek(SeekFrom::Start(0));
            file.write_all(&ts.to_le_bytes()).is_ok()
        }
        Err(e) => {
            eprintln!("[gaudium] observatory watch file {} write failed: {e}", path.display());
            false
        }
    }
}

fn read_watch_file(path: &PathBuf) -> Option<u64> {
    let mut file = std::fs::File::open(path).ok()?;
    let mut buf = [0u8; 8];
    file.read_exact(&mut buf).ok()?;
    Some(u64::from_le_bytes(buf))
}

/// Returns (creating lazily) the private 8-byte watch-timestamp file path shared between
/// the HTTP parent and isolated Direct workers so workers skip card-side copies unless
/// `/gaudium/observatory` was polled recently (or `--observatory-trace` is recording).
/// When nobody is watching yet (`initial == 0`), the marker file is removed immediately
/// after verifying writability and only recreated once `/gaudium/observatory` is polled.
pub(crate) fn watch_path() -> Option<PathBuf> {
    let mut guard = watch_slot().lock().unwrap_or_else(|e| e.into_inner());
    if let Some(path) = guard.as_ref() {
        return Some(path.clone());
    }
    let dir = if std::path::Path::new("/dev/shm").is_dir() {
        PathBuf::from("/dev/shm")
    } else {
        std::env::temp_dir()
    };
    let path = dir.join(format!("gaudium-obs-watch-{}-{}.bin", std::process::id(), new_id()));
    let initial = if options::get().trace.is_some() {
        LOCAL_WATCH_MS.store(u64::MAX, Ordering::Release);
        u64::MAX
    } else {
        LOCAL_WATCH_MS.load(Ordering::Acquire)
    };
    if !write_watch_file(&path, initial, true) {
        return None;
    }
    if initial == 0 {
        let _ = std::fs::remove_file(&path);
    }
    OWNS_WATCH_FILE.store(true, Ordering::Release);
    *guard = Some(path.clone());
    Some(path)
}

/// Configures the watch-timestamp file path inside an isolated Direct worker.
/// Workers never delete the parent's watch marker on exit.
pub(crate) fn set_watch_path(path: Option<PathBuf>) {
    OWNS_WATCH_FILE.store(false, Ordering::Release);
    *watch_slot().lock().unwrap_or_else(|e| e.into_inner()) = path;
    LAST_WATCH_READ_MS.store(0, Ordering::Release);
}

/// Removes the server's watch marker file once nobody has polled `/gaudium/observatory`
/// for the watch window (`WATCH_WINDOW_MS`), keeping the path in memory so a later poll
/// recreates it for running workers. Never removes a `--observatory-trace` (`u64::MAX`) marker.
pub(crate) fn prune_idle_watch() {
    prune_idle_watch_at(now_ms());
}

fn prune_idle_watch_at(now: u64) {
    if !OWNS_WATCH_FILE.load(Ordering::Acquire) {
        return;
    }
    let local = LOCAL_WATCH_MS.load(Ordering::Acquire);
    if local == 0 || local == u64::MAX || watched_at(now, local) {
        return;
    }
    let guard = watch_slot().lock().unwrap_or_else(|e| e.into_inner());
    // Re-check under the lock and atomically claim zeroing via CAS so a concurrent poll
    // that refreshed LOCAL_WATCH_MS is never clobbered or unlinked.
    let cur = LOCAL_WATCH_MS.load(Ordering::Acquire);
    if cur == 0 || cur == u64::MAX || watched_at(now, cur) {
        return;
    }
    if LOCAL_WATCH_MS
        .compare_exchange(cur, 0, Ordering::AcqRel, Ordering::Acquire)
        .is_err()
    {
        return;
    }
    if let Some(path) = guard.as_ref() {
        let _ = std::fs::remove_file(path);
    }
    LAST_WATCH_WRITE_MS.store(0, Ordering::Release);
}

/// Removes the server's watch marker file unconditionally on server shutdown and clears
/// local watch state so a restarted server never inherits an active marker.
pub(crate) fn cleanup_watch_file() {
    let mut guard = watch_slot().lock().unwrap_or_else(|e| e.into_inner());
    if OWNS_WATCH_FILE.swap(false, Ordering::AcqRel) {
        if let Some(path) = guard.take() {
            let _ = std::fs::remove_file(path);
        }
    } else {
        *guard = None;
    }
    LOCAL_WATCH_MS.store(0, Ordering::Release);
    LAST_WATCH_WRITE_MS.store(0, Ordering::Release);
    LAST_WATCH_READ_MS.store(0, Ordering::Release);
}

/// Records that an observer polled or exported `/gaudium/observatory` right now.
pub(crate) fn mark_watched() {
    if options::get().trace.is_some() {
        return;
    }
    let now = now_ms().max(1);
    let prev = LOCAL_WATCH_MS.load(Ordering::Acquire);
    if prev == u64::MAX {
        return;
    }
    LOCAL_WATCH_MS.store(now, Ordering::Release);
    let last_w = LAST_WATCH_WRITE_MS.load(Ordering::Relaxed);
    if last_w == 0 || now.saturating_sub(last_w) >= WATCH_WRITE_INTERVAL_MS {
        let guard = watch_slot().lock().unwrap_or_else(|e| e.into_inner());
        if let Some(path) = guard.as_ref() {
            if write_watch_file(path, now, false) {
                LAST_WATCH_WRITE_MS.store(now, Ordering::Relaxed);
            }
        }
    }
}

fn watched_at(now: u64, ts: u64) -> bool {
    ts == u64::MAX || (ts != 0 && now.saturating_sub(ts) < WATCH_WINDOW_MS)
}

/// Whether card-side observatory copies should run for the current decode step.
/// Always true when `--observatory-trace` is recording to a file; otherwise true
/// only when `/gaudium/observatory` was polled within the last ~10 seconds.
pub(crate) fn is_watched() -> bool {
    if options::get().trace.is_some() {
        return true;
    }
    let now = now_ms();
    let local = LOCAL_WATCH_MS.load(Ordering::Acquire);
    if watched_at(now, local) {
        return true;
    }
    if OWNS_WATCH_FILE.load(Ordering::Acquire) {
        prune_idle_watch_at(now);
        return false;
    }
    let last_r = LAST_WATCH_READ_MS.load(Ordering::Relaxed);
    if last_r == 0 || now.saturating_sub(last_r) >= WATCH_READ_INTERVAL_MS {
        LAST_WATCH_READ_MS.store(now, Ordering::Relaxed);
        let path = watch_slot().lock().unwrap_or_else(|e| e.into_inner()).clone();
        if let Some(path) = path {
            if let Some(ts) = read_watch_file(&path) {
                if ts > local {
                    LOCAL_WATCH_MS.store(ts, Ordering::Release);
                }
                return watched_at(now, ts);
            }
        }
    }
    false
}

/// `targets`: for each Direct backend, whether it is selected and whether it
/// was given a staged NIC profile.
pub fn validate_targets(targets: &[(bool, bool)]) -> Result<(), String> {
    if options::get().observatory
        && (!targets.iter().any(|t| t.0) || targets.iter().any(|&(model, profile)| model != profile))
    {
        return Err("Observatory requires Direct and its staged observer profile for every Direct model (--direct-nic or --q4-direct-nic).".into());
    }
    Ok(())
}

/// Which stock-firmware Direct backends get the staged profile: `--direct-nic`
/// serves every one that is selected, `--q3-direct-nic` is its older
/// spelling for Qwen 3.8 alone. `rest`: whether each of the other backends it is for
/// is selected. Returns the Qwen 3.8 profile and those of the rest, in order.
pub fn stock_profiles(
    shared: Option<std::path::PathBuf>,
    q3_only: Option<std::path::PathBuf>,
    q3: bool,
    rest: [bool; 4],
) -> Result<(Option<std::path::PathBuf>, [Option<std::path::PathBuf>; 4]), String> {
    if shared.is_some() && q3_only.is_some() {
        return Err("give the Direct NIC profile once: --direct-nic or --q3-direct-nic".into());
    }
    if q3_only.is_some() && !q3 {
        return Err("--q3-direct-nic requires --q3-direct".into());
    }
    if shared.is_some() && !q3 && rest == [false; 4] {
        return Err("--direct-nic requires --q3-direct, --mg-direct, --g4-direct, --ik2-direct or --nemochonk-direct".into());
    }
    Ok((
        q3_only.or_else(|| shared.clone().filter(|_| q3)),
        rest.map(|on| shared.clone().filter(|_| on)),
    ))
}

#[derive(Default)]
struct Ring {
    frames: VecDeque<Arc<str>>,
    latest: u64,
}

fn hub() -> &'static Mutex<Ring> {
    static HUB: OnceLock<Mutex<Ring>> = OnceLock::new();
    HUB.get_or_init(Mutex::default)
}

pub(crate) fn new_id() -> String {
    use std::sync::atomic::{AtomicU64, Ordering};
    static COUNT: AtomicU64 = AtomicU64::new(0);
    let ns = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_nanos();
    format!("{ns:x}-{:x}", COUNT.fetch_add(1, Ordering::Relaxed))
}

impl Ring {
    fn push(&mut self, frame: Arc<str>) {
        if self.frames.len() == CAPACITY {
            self.frames.pop_front();
        }
        self.frames.push_back(frame);
        self.latest += 1;
    }

    // A missing cursor means the newest page. A specified cursor advances
    // from its exclusive lower bound, even if the ring wrapped since polling.
    fn read(&self, since: Option<u64>, limit: usize, reset: bool) -> Page {
        let before = self.latest - self.frames.len() as u64;
        let reset = reset || since.is_some_and(|n| n > self.latest);
        let since = if reset { None } else { since };
        let from = since
            .unwrap_or_else(|| self.latest.saturating_sub(limit as u64))
            .max(before);
        let frames = self
            .frames
            .iter()
            .skip((from - before) as usize)
            .take(limit)
            .cloned()
            .collect();
        Page {
            latest: self.latest,
            from,
            lost: since.map_or(0, |n| before.saturating_sub(n)),
            reset,
            frames,
        }
    }
}

fn valid_run(id: &str) -> bool {
    !id.is_empty()
        && id.len() <= 80
        && id
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || b"._-".contains(&b))
}

// Both internal publishers use Step::json. Check the fixed prefix once
// before accepting a record, so agents can filter a page by run without
// re-parsing a full matrix for each unrelated record.
fn run_id(record: &str) -> Option<&str> {
    let rest = record.strip_prefix("{\"schema\":\"gaudium.observatory.v1\",\"run\":\"")?;
    let (id, _) = rest.split_once("\",")?;
    valid_run(id).then_some(id)
}

pub(crate) fn publish(record: String) -> Result<(), &'static str> {
    if record.len() > MAX_RECORD
        || run_id(&record).is_none()
        || !record.ends_with('}')
        || record.contains(['\r', '\n'])
    {
        return Err("invalid Direct observation record");
    }
    hub()
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .push(record.into());
    Ok(())
}

/// Used only in an isolated alias worker. Send completed records ahead of
/// the next ordinary token response and at request end on its private link.
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
pub(crate) fn forward() -> VecDeque<Arc<str>> {
    std::mem::take(&mut hub().lock().unwrap_or_else(|e| e.into_inner()).frames)
}

struct Page {
    latest: u64,
    from: u64,
    lost: u64,
    reset: bool,
    frames: Vec<Arc<str>>,
}

impl Page {
    fn cursor(&self, stream: &str, enabled: bool) -> String {
        format!(
            "\"enabled\":{enabled},\"stream\":\"{stream}\",\"capacity\":{CAPACITY},\"latest\":{},\"next\":{},\"lost\":{},\"reset\":{},",
            self.latest, self.from + self.frames.len() as u64, self.lost, self.reset
        )
    }
    fn select(&mut self, run: Option<&str>) -> Result<(), &'static str> {
        let id = match run {
            None => return Ok(()),
            Some("latest") => match self.frames.last() {
                Some(last) => run_id(last).ok_or("Invalid stored frame")?.to_owned(),
                None => return Ok(()),
            },
            Some(id) if valid_run(id) => id.to_owned(),
            Some(_) => return Err("Invalid run identifier"),
        };
        self.frames.retain(|frame| run_id(frame) == Some(&id));
        Ok(())
    }
    fn json(self, cursor: &str) -> String {
        let mut body = format!("{{\"schema\":\"{SCHEMA}\",{cursor}\"frames\":[");
        for (i, frame) in self.frames.iter().enumerate() {
            if i != 0 {
                body.push(',');
            }
            body.push_str(frame);
        }
        body.push_str("]}");
        body
    }
}

pub(crate) fn snapshot(
    since: Option<&str>,
    limit: Option<&str>,
    stream: Option<&str>,
    view: Option<&str>,
    layer: Option<&str>,
    run: Option<&str>,
) -> Result<String, &'static str> {
    if options::get().observatory {
        mark_watched();
    }
    static STREAM: OnceLock<String> = OnceLock::new();
    let id = STREAM.get_or_init(new_id);
    let since = since
        .map(str::parse::<u64>)
        .transpose()
        .map_err(|_| "Invalid since cursor")?;
    let limit = limit
        .unwrap_or("128")
        .parse::<usize>()
        .ok()
        .filter(|n| (1..=CAPACITY).contains(n))
        .ok_or("Expected limit in 1..1024")?;
    let mut page = hub().lock().unwrap_or_else(|e| e.into_inner()).read(
        since,
        limit,
        stream.is_some_and(|s| s != id),
    );
    // All potentially large string copies happen after releasing the writer.
    // The cursor counts scanned records even if a filter matches none.
    let cursor = page.cursor(id, options::get().observatory);
    page.select(run)?;
    match view.unwrap_or("frames") {
        "frames" if layer.is_none() => Ok(page.json(&cursor)),
        "report" => {
            let mut report = report::Report::new(layer)?;
            for f in &page.frames {
                report.line(f)?;
            }
            Ok(report.json(&cursor))
        }
        _ => Err("Expected view=frames or view=report with optional layer"),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::json::parse_json;

    #[test]
    fn run_filter_uses_scanned_cursor_across_mixed_windows() {
        let mut ring = Ring::default();
        for run in ["first", "second", "second"] {
            ring.push(format!(r#"{{"schema":"{SCHEMA}","run":"{run}","step":1}}"#).into());
        }
        for (filter, count) in [("latest", 2), ("first", 1), ("absent", 0)] {
            let mut page = ring.read(None, CAPACITY, false);
            let cursor = page.cursor("test", true);
            page.select(Some(filter)).unwrap();
            let v = parse_json(&page.json(&cursor)).unwrap();
            assert_eq!(v.get("next").unwrap().as_u64(), Some(3));
            assert_eq!(v.get("frames").unwrap().as_array().unwrap().len(), count);
        }
        assert!(ring.read(None, 1, false).select(Some("bad id")).is_err());
        assert!(publish(format!(
            r#"{{"schema":"{SCHEMA}","run":"bad id","step":0}}"#
        ))
        .is_err());
    }

    #[test]
    fn cursor_counts_lost_records_and_pages_without_duplicates() {
        let mut ring = Ring::default();
        for i in 1..=CAPACITY + 10 {
            ring.push(i.to_string().into());
        }
        let p = ring.read(Some(3), 4, false);
        assert_eq!((p.lost, p.from, p.frames.len()), (7, 10, 4));
        let cursor = p.cursor("test", true);
        let v = parse_json(&p.json(&cursor)).unwrap();
        assert_eq!(v.get("next").unwrap().as_u64(), Some(14));
        assert_eq!(v.get("frames").unwrap().dump(), "[11,12,13,14]");
        let p = ring.read(Some(14), 2, false);
        assert_eq!(&*p.frames[0], "15");
        assert!(ring.read(Some(ring.latest), 1, false).frames.is_empty());
        for p in [ring.read(Some(4), 1, true), ring.read(Some(ring.latest + 1), 1, false)] {
            assert!(p.reset);
            assert_eq!(p.from + 1, ring.latest);
        }
        assert!(snapshot(Some("-3"), None, None, None, None, None).is_err());
        assert!(snapshot(None, Some("1024"), None, None, None, None).is_ok());
        assert!(snapshot(None, Some("1025"), None, None, None, None).is_err());
        assert!(snapshot(None, Some("0"), None, None, None, None).is_err());
    }

    #[test]
    fn watch_window_enables_on_poll_and_expires_after_ten_seconds() {
        assert!(!watched_at(100_000, 0));
        assert!(watched_at(100_000, 95_000));
        assert!(watched_at(100_000, 90_001));
        assert!(!watched_at(100_000, 90_000));
        assert!(!watched_at(200_000, 100_000));
        assert!(watched_at(999_999_999, u64::MAX));
        // Round-trip the cross-process 8-byte watch file and verify u64::MAX is never clobbered.
        let path = std::env::temp_dir().join(format!("gaudium-obs-watch-test-{}.bin", new_id()));
        assert!(write_watch_file(&path, 123_456_789, true));
        assert_eq!(read_watch_file(&path), Some(123_456_789));
        assert!(write_watch_file(&path, u64::MAX, false));
        assert_eq!(read_watch_file(&path), Some(u64::MAX));
        let prev_local = LOCAL_WATCH_MS.swap(u64::MAX, Ordering::AcqRel);
        let prev_owns = OWNS_WATCH_FILE.swap(true, Ordering::AcqRel);
        let prev_path = watch_slot().lock().unwrap().replace(path.clone());
        mark_watched();
        assert_eq!(read_watch_file(&path), Some(u64::MAX));
        assert_eq!(LOCAL_WATCH_MS.load(Ordering::Acquire), u64::MAX);
        // Idle pruning never removes a --observatory-trace (u64::MAX) marker.
        prune_idle_watch_at(u64::MAX - 1);
        assert!(path.exists());
        // Normal watch marker is pruned after the 10 s window expires, then recreated on re-poll.
        let poll_ts = now_ms().max(1);
        LOCAL_WATCH_MS.store(poll_ts, Ordering::Release);
        LAST_WATCH_WRITE_MS.store(0, Ordering::Release);
        assert!(write_watch_file(&path, poll_ts, false));
        prune_idle_watch_at(poll_ts + WATCH_WINDOW_MS - 1);
        assert!(path.exists(), "still within 10 s watch window");
        prune_idle_watch_at(poll_ts + WATCH_WINDOW_MS);
        assert!(!path.exists(), "watch marker must be removed once idle");
        assert_eq!(LOCAL_WATCH_MS.load(Ordering::Acquire), 0);
        // A new poll recreates the watch file for live workers.
        mark_watched();
        assert!(path.exists(), "re-poll must recreate the watch marker");
        assert!(read_watch_file(&path).is_some_and(|ts| ts > 0));
        // Shutdown cleanup removes the owned watch file unconditionally and clears local state.
        cleanup_watch_file();
        assert!(!path.exists(), "cleanup_watch_file must remove owned marker");
        assert_eq!(LOCAL_WATCH_MS.load(Ordering::Acquire), 0);
        // A worker (set_watch_path) never deletes the parent's watch marker on cleanup.
        assert!(write_watch_file(&path, 555_555, true));
        set_watch_path(Some(path.clone()));
        cleanup_watch_file();
        assert!(path.exists(), "worker cleanup must not unlink parent marker");
        let _ = std::fs::remove_file(&path);
        *watch_slot().lock().unwrap() = prev_path;
        OWNS_WATCH_FILE.store(prev_owns, Ordering::Release);
        LOCAL_WATCH_MS.store(prev_local, Ordering::Release);
    }
}
