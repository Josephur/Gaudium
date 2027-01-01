//! Background heartbeat writer thread, atomic JSON status flushing, `/proc` memory readers,
//! and JSON value formatting.

use std::fs;
use std::io::{self, Write};
use std::os::unix::fs::PermissionsExt;
use std::path::Path;
use std::sync::{Condvar, Weak};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use super::lock::note_holder;
use super::timing::{ms, Laps, Part, Split, Tally, SLOW_WRITE};
use super::*;

pub(super) fn read_hostname() -> Option<String> {
    fs::read_to_string("/proc/sys/kernel/hostname")
        .ok()
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
}

fn read_proc_ram_gb() -> Option<[Option<f64>; 5]> {
    let text = fs::read_to_string("/proc/self/status").ok()?;
    let keys = ["VmRSS:", "RssAnon:", "RssFile:", "RssShmem:", "VmSwap:"];
    let mut vals = [None; 5];
    for line in text.lines() {
        for (i, key) in keys.iter().enumerate() {
            if let Some(rest) = line.strip_prefix(key) {
                if let Some(num_str) = rest.split_whitespace().next() {
                    if let Ok(kb) = num_str.parse::<f64>() {
                        vals[i] = Some(kb * 1024.0 / 1e9);
                    }
                }
            }
        }
    }
    vals[0].map(|_| vals)
}

pub(super) fn json_quote(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 2);
    out.push('"');
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            c if (c as u32) < 0x20 => out.push_str(&format!("\\u{:04x}", c as u32)),
            c => out.push(c),
        }
    }
    out.push('"');
    out
}

pub(super) fn json_opt_f64(v: Option<f64>, prec: usize) -> String {
    match v {
        Some(x) if x.is_finite() && x >= 0.0 => format!("{x:.prec$}"),
        _ => "null".to_string(),
    }
}

pub(super) const STOP_GRACE: Duration = Duration::from_millis(25);

// Two consecutive reporters in one process use the same record name. Only their writers
// wait for one another, so a retired writer cannot unlink its replacement's record.
// A live path has one active publisher, even if a replacement starts before the old one retires.
static RECORD_WRITERS: Mutex<Vec<(PathBuf, Weak<Mutex<()>>)>> = Mutex::new(Vec::new());

pub(super) fn record_gate(path: &Path) -> Arc<Mutex<()>> {
    let mut writers = RECORD_WRITERS.lock().unwrap_or_else(|e| e.into_inner());
    writers.retain(|(_, writer)| writer.strong_count() > 0);
    if let Some(writer) = writers.iter().find(|(record, _)| record == path)
        .and_then(|(_, writer)| writer.upgrade())
    {
        writer
    } else {
        let writer = Arc::new(Mutex::new(()));
        writers.push((path.to_owned(), Arc::downgrade(&writer)));
        writer
    }
}

#[cfg(test)]
#[derive(Debug, Clone, PartialEq, Eq)]
pub(super) enum TestEvent {
    Published {
        record_json: Option<String>,
        holder_text: Option<String>,
        detached: bool,
    },
    CleaningUp {
        record_existed: bool,
    },
}

#[cfg(test)]
#[derive(Default, Clone, Copy, PartialEq, Eq)]
pub(super) enum TestDropMode {
    /// Production behavior: wait up to `STOP_GRACE` (25 ms), then detach.
    #[default]
    RealGrace,
    /// Healthy drop controlled by events: wait for the worker to finish without detaching on a clock.
    WaitForWorker,
    /// Detached drop controlled by events: detach immediately while the worker is still running.
    DetachWhileRunning,
}

#[cfg(test)]
#[derive(Default, Clone, Copy)]
pub(super) struct TestWriterConfig {
    pub(super) hold_after_flush: bool,
    pub(super) drop_mode: TestDropMode,
}

#[cfg(test)]
std::thread_local! {
    static NEXT_TEST_CONFIG: std::cell::Cell<TestWriterConfig> = const {
        std::cell::Cell::new(TestWriterConfig {
            hold_after_flush: false,
            drop_mode: TestDropMode::RealGrace,
        })
    };
}

#[cfg(test)]
pub(super) fn configure_next_writer_for_test(cfg: TestWriterConfig) {
    NEXT_TEST_CONFIG.with(|cell| cell.set(cfg));
}

#[cfg(test)]
#[derive(Default)]
struct TestSyncState {
    stopped: bool,
    path_writes: u64,
    flushes: u64,
    completed: u64,
    retired: bool,
    /// The closing line was written, if there was one.
    closed: bool,
    hold_after_flush: bool,
    held_after_flush: bool,
    drop_mode: TestDropMode,
    events: Vec<TestEvent>,
}

/// Outer deadlock watchdog for test event waits; never selects a branch or alters event ordering.
#[cfg(test)]
pub(super) const TEST_WATCHDOG: Duration = Duration::from_secs(60);

/// The newest record of one phase that reached the live directory.
#[derive(Debug, Clone, Copy, PartialEq)]
struct Published {
    ts: f64,
    request_seq: u64,
    gen_tokens: u64,
}

/// The phases this writer has published, each with its newest record.
type PublishedPhases = BTreeMap<String, Published>;

#[derive(Default)]
struct Wake {
    stop: bool,
    requested: u64,
    taken: u64,
    /// When the first forced update that no record holds yet was asked for.
    asked: Option<Instant>,
    #[cfg(any(test, feature = "test-support"))]
    completed: u64,
}

pub(super) struct Writer {
    state: Arc<Mutex<State>>,
    heartbeat: bool,
    wake: Mutex<Wake>,
    changed: Condvar,
    dirty: AtomicBool,
    detached: AtomicBool,
    pub(super) path: PathBuf,
    tmp_path: PathBuf,
    job_copy: Option<(PathBuf, PathBuf)>,
    lock_dir: Option<PathBuf>,
    holder_path: Option<PathBuf>,
    holder_tmp_path: Option<PathBuf>,
    card_owner: Option<String>,
    shm_path: Option<PathBuf>,
    shm_access: Mutex<()>,
    #[cfg(test)]
    pub(super) last_writer: Mutex<Option<std::thread::ThreadId>>,
    #[cfg(test)]
    pub(super) tally_for_test: Mutex<Tally>,
    #[cfg(test)]
    pub(super) closing_for_test: Mutex<String>,
    #[cfg(test)]
    test_sync: (Mutex<TestSyncState>, Condvar),
}

impl Writer {
    #[allow(clippy::too_many_arguments)]
    pub(super) fn new(
        state: Arc<Mutex<State>>,
        heartbeat: bool,
        path: PathBuf,
        tmp_path: PathBuf,
        job_copy: Option<(PathBuf, PathBuf)>,
        lock_dir: Option<PathBuf>,
        holder_path: Option<PathBuf>,
        holder_tmp_path: Option<PathBuf>,
        card_owner: Option<String>,
        shm_path: Option<PathBuf>,
    ) -> Self {
        #[cfg(test)]
        let test_cfg = NEXT_TEST_CONFIG.with(|cell| cell.take());
        Self {
            state,
            heartbeat,
            wake: Mutex::new(Wake { requested: 1, asked: Some(Instant::now()), ..Wake::default() }),
            changed: Condvar::new(),
            dirty: AtomicBool::new(false),
            detached: AtomicBool::new(false),
            path,
            tmp_path,
            job_copy,
            lock_dir,
            holder_path,
            holder_tmp_path,
            card_owner,
            shm_path,
            shm_access: Mutex::new(()),
            #[cfg(test)]
            last_writer: Mutex::new(None),
            #[cfg(test)]
            tally_for_test: Mutex::new(Tally::default()),
            #[cfg(test)]
            closing_for_test: Mutex::new(String::new()),
            #[cfg(test)]
            test_sync: (
                Mutex::new(TestSyncState {
                    hold_after_flush: test_cfg.hold_after_flush,
                    drop_mode: test_cfg.drop_mode,
                    ..TestSyncState::default()
                }),
                Condvar::new(),
            ),
        }
    }

    // TODO(proof #1217): a poisoned wake mailbox still lets callers wake or stop the
    // writer and lets the worker publish any pending forced update before retiring its record.
    fn lock_wake(&self) -> std::sync::MutexGuard<'_, Wake> {
        self.wake.lock().unwrap_or_else(|e| e.into_inner())
    }

    fn request(&self) {
        let mut wake = self.lock_wake();
        let was_empty = wake.requested == wake.taken;
        wake.requested = wake.requested.saturating_add(1);
        wake.asked.get_or_insert_with(Instant::now);
        if was_empty {
            self.changed.notify_one();
        }
    }

    pub(super) fn stop(&self) {
        self.lock_wake().stop = true;
        self.changed.notify_one();
        #[cfg(test)]
        {
            let (lock, cv) = &self.test_sync;
            lock.lock().unwrap_or_else(|e| e.into_inner()).stopped = true;
            cv.notify_all();
        }
    }

    pub(super) fn detach(&self) {
        self.detached.store(true, Ordering::Release);
        // The opener still owns the card here. Only the memory filesystem is touched,
        // under the lock that excludes any in-progress sidecar update.
        self.clear_hbm(true);
    }

    #[cfg(test)]
    pub(super) fn last_writer(&self) -> Option<std::thread::ThreadId> {
        *self.last_writer.lock().unwrap()
    }

    #[cfg(test)]
    pub(super) fn drop_mode_for_test(&self) -> TestDropMode {
        self.test_sync.0.lock().unwrap_or_else(|e| e.into_inner()).drop_mode
    }

    #[cfg(test)]
    pub(super) fn is_detached_for_test(&self) -> bool {
        self.detached.load(Ordering::Acquire)
    }

    #[cfg(test)]
    pub(super) fn poison_wake_for_test(self: &Arc<Self>) {
        let w = Arc::clone(self);
        let res = std::thread::spawn(move || {
            let _guard = w.lock_wake();
            panic!("intentional wake mailbox poison");
        })
        .join();
        assert!(res.is_err());
        assert!(self.wake.lock().is_err(), "wake mailbox must be poisoned");
    }

    /// A forced update whose wake-up comes `delay` late: the waiting writer cannot run before that.
    #[cfg(test)]
    pub(super) fn request_with_slow_wake_for_test(&self, delay: Duration) {
        let mut wake = self.lock_wake();
        wake.requested += 1;
        wake.asked.get_or_insert_with(Instant::now);
        self.changed.notify_one();
        std::thread::sleep(delay);
    }

    #[cfg(test)]
    pub(super) fn pending_for_test(&self) -> u64 {
        let wake = self.lock_wake();
        wake.requested.saturating_sub(wake.taken)
    }

    #[cfg(test)]
    pub(super) fn requested_for_test(&self) -> u64 {
        self.lock_wake().requested
    }

    #[cfg(test)]
    pub(super) fn path_writes_for_test(&self) -> u64 {
        self.test_sync.0.lock().unwrap_or_else(|e| e.into_inner()).path_writes
    }

    #[cfg(test)]
    pub(super) fn flushes_for_test(&self) -> u64 {
        self.test_sync.0.lock().unwrap_or_else(|e| e.into_inner()).flushes
    }

    #[cfg(test)]
    pub(super) fn events_for_test(&self) -> Vec<TestEvent> {
        self.test_sync.0.lock().unwrap_or_else(|e| e.into_inner()).events.clone()
    }

    #[cfg(test)]
    fn wait_test_sync(&self, what: &str, mut pred: impl FnMut(&TestSyncState) -> bool) {
        let (lock, cv) = &self.test_sync;
        let guard = lock.lock().unwrap_or_else(|e| e.into_inner());
        let (guard, _) = cv
            .wait_timeout_while(guard, TEST_WATCHDOG, |st| !pred(st))
            .unwrap_or_else(|e| e.into_inner());
        assert!(pred(&guard), "timed out waiting for live writer: {what}");
    }

    #[cfg(test)]
    pub(super) fn wait_path_writes_for_test(&self, target: u64) {
        self.wait_test_sync("record path publication", |st| st.path_writes >= target);
    }

    #[cfg(test)]
    pub(super) fn wait_flushes_for_test(&self, target: u64) {
        self.wait_test_sync("flush completion", |st| st.flushes >= target);
    }

    #[cfg(test)]
    pub(super) fn wait_completed_for_test(&self, target: u64) {
        self.wait_test_sync("requested update publication", |st| st.completed >= target);
    }

    #[cfg(test)]
    pub(super) fn wait_retired_for_test(&self) {
        self.wait_test_sync("writer retirement", |st| st.retired);
    }

    #[cfg(test)]
    pub(super) fn wait_closed_for_test(&self) {
        self.wait_test_sync("the writer's closing line", |st| st.closed);
    }

    #[cfg(test)]
    pub(super) fn wait_until_held_after_flush_for_test(&self) {
        self.wait_test_sync("worker to pause after flush", |st| st.held_after_flush);
    }

    #[cfg(test)]
    pub(super) fn wait_until_stop_requested_for_test(&self) {
        self.wait_test_sync("drop to request stop", |st| st.stopped);
    }

    #[cfg(test)]
    pub(super) fn release_flush_for_test(&self) {
        let (lock, cv) = &self.test_sync;
        lock.lock().unwrap_or_else(|e| e.into_inner()).hold_after_flush = false;
        cv.notify_all();
    }

    #[cfg(test)]
    fn note_path_written_for_test(&self) {
        let (lock, cv) = &self.test_sync;
        lock.lock().unwrap_or_else(|e| e.into_inner()).path_writes += 1;
        cv.notify_all();
    }

    #[cfg(test)]
    fn after_flush_for_test(&self) {
        let event = TestEvent::Published {
            record_json: fs::read_to_string(&self.path).ok(),
            holder_text: self.holder_path.as_ref().and_then(|p| fs::read_to_string(p).ok()),
            detached: self.detached.load(Ordering::Acquire),
        };
        let (lock, cv) = &self.test_sync;
        let mut st = lock.lock().unwrap_or_else(|e| e.into_inner());
        st.events.push(event);
        st.flushes += 1;
        cv.notify_all();
        if st.hold_after_flush {
            st.held_after_flush = true;
            cv.notify_all();
            let mut st = cv
                .wait_while(st, |s| s.hold_after_flush)
                .unwrap_or_else(|e| e.into_inner());
            st.held_after_flush = false;
            cv.notify_all();
        }
    }

    #[cfg(test)]
    fn before_cleanup_for_test(&self) {
        let record_existed = self.path.is_file();
        let (lock, _) = &self.test_sync;
        lock.lock()
            .unwrap_or_else(|e| e.into_inner())
            .events
            .push(TestEvent::CleaningUp { record_existed });
    }

    #[cfg(test)]
    fn note_retired_for_test(&self) {
        let (lock, cv) = &self.test_sync;
        lock.lock().unwrap_or_else(|e| e.into_inner()).retired = true;
        cv.notify_all();
    }

    #[cfg(any(test, feature = "test-support"))]
    pub(super) fn flush_for_test(&self) {
        let mut wake = self.lock_wake();
        wake.asked.get_or_insert_with(Instant::now);
        wake.requested = wake.requested.saturating_add(1);
        let requested = wake.requested;
        self.changed.notify_one();
        let (wake, _) = self.changed.wait_timeout_while(
            wake, Duration::from_secs(60), |w| w.completed < requested,
        ).unwrap_or_else(|e| e.into_inner());
        let completed = wake.completed;
        drop(wake);
        assert!(completed >= requested, "live writer did not publish");
    }

    pub(super) fn run(&self) {
        let gate = record_gate(&self.path);
        let record_guard = gate.lock().unwrap_or_else(|e| e.into_inner());
        let retirement = Retire(self);

        let mut coalesced = 0u64;
        let mut failed = 0u64;
        let mut last_error = None;
        let mut tally = Tally::default();
        let mut asked = None;
        let mut published = PublishedPhases::new();
        let mut wake = self.lock_wake();
        loop {
            let idle = Instant::now();
            let mut periodic = false;
            if wake.requested == wake.taken && !wake.stop {
                let (guard, timeout) = self
                    .changed
                    .wait_timeout(wake, Duration::from_secs(1))
                    .unwrap_or_else(|e| e.into_inner());
                wake = guard;
                periodic = timeout.timed_out();
            }

            let pending = wake.requested.saturating_sub(wake.taken);
            if pending == 0 && wake.stop {
                break;
            }
            if pending == 0 && !(periodic && (self.heartbeat || self.dirty.load(Ordering::Relaxed))) {
                continue;
            }
            wake.taken = wake.requested;
            // (a forced update whose record could not be written still waits)
            let newly = wake.asked.take();
            if let Some(newly) = newly {
                tally.woken(idle, newly, Instant::now());
            }
            asked = asked.or(newly);
            coalesced = coalesced.saturating_add(pending.saturating_sub(1));
            self.dirty.store(false, Ordering::Relaxed);
            drop(wake);

            // Neither the mailbox nor the state lock is held by any filesystem operation.
            let done = flush(self, pending > 0, &mut published, &mut asked);
            #[cfg(test)]
            self.after_flush_for_test();
            if let Some(done) = done {
                tally.published(done.split, done.ts);
                if let Some(placed) = done.placed {
                    tally.placed(done.read, placed, asked.take());
                }
                for err in done.errors.into_iter().flatten() {
                    failed = failed.saturating_add(1);
                    last_error = Some(err);
                    self.dirty.store(true, Ordering::Relaxed);
                }
            }
            #[cfg(test)]
            {
                *self.tally_for_test.lock().unwrap() = tally.clone();
            }

            wake = self.lock_wake();
            #[cfg(any(test, feature = "test-support"))]
            {
                wake.completed = wake.taken;
                self.changed.notify_all();
            }
            #[cfg(test)]
            {
                let (lock, cv) = &self.test_sync;
                lock.lock().unwrap_or_else(|e| e.into_inner()).completed = wake.taken;
                cv.notify_all();
            }
        }
        drop(wake);
        let cleanup_start = Instant::now();
        drop(retirement);
        let cleanup = cleanup_start.elapsed();
        drop(record_guard);
        if failed > 0 || tally.late() || cleanup > SLOW_WRITE {
            let failure = last_error.map_or_else(String::new, |err| format!(" (last error: {err})"));
            let line = format!(
                "[gaudium] live reporter: {failed} record writes failed{failure}, {coalesced} updates coalesced, {}, cleanup {:.1} ms",
                tally.text(), ms(cleanup),
            );
            eprintln!("{line}");
            #[cfg(test)]
            {
                *self.closing_for_test.lock().unwrap() = line;
            }
        }
        #[cfg(test)]
        {
            let (lock, cv) = &self.test_sync;
            lock.lock().unwrap_or_else(|e| e.into_inner()).closed = true;
            cv.notify_all();
        }
    }

    fn clear_hbm(&self, detaching: bool) {
        if let Some(shm) = &self.shm_path {
            let _access = self.shm_access.lock().unwrap_or_else(|e| e.into_inner());
            if detaching || !self.detached.load(Ordering::Acquire) {
                let _ = fs::remove_file(shm);
            }
        }
    }

    fn cleanup(&self) {
        #[cfg(test)]
        self.before_cleanup_for_test();
        self.clear_hbm(false);
        let _ = fs::remove_file(&self.path);
        let _ = fs::remove_file(&self.tmp_path);
        if let Some((path, tmp)) = &self.job_copy {
            let _ = fs::remove_file(path);
            let _ = fs::remove_file(tmp);
        }
        // The holder itself belongs to the card-lock tool.
        if let Some(tmp) = &self.holder_tmp_path {
            let _ = fs::remove_file(tmp);
        }
    }
}

/// Declared after the record lock, so a replacement cannot publish until cleanup completes.
struct Retire<'a>(&'a Writer);

impl Drop for Retire<'_> {
    fn drop(&mut self) {
        self.0.cleanup();
        #[cfg(test)]
        self.0.note_retired_for_test();
    }
}

/// Forced state changes wake the writer. Ordinary token progress uses its one-second timer.
pub(super) fn request_write(shared: &Shared, force: bool) {
    note_progress();
    if let Some(writer) = &shared.writer {
        if force {
            writer.request();
        } else if !writer.heartbeat {
            writer.dirty.store(true, Ordering::Relaxed);
        }
    }
}

/// One publication that was tried.
struct Flushed {
    errors: [Option<io::Error>; 2],
    split: Split,
    /// When the record was read from the state, on the wall clock and on the monotonic one.
    ts: f64,
    read: Instant,
    /// When the record replaced the live one, unless that failed.
    placed: Option<Instant>,
}

/// Publishes the state of now. `None`: an unforced write so soon after the last one is left out.
/// `asked` is when the first forced update of the record was asked for. An update asked for after
/// the mailbox was taken and before the state was read is in this record, so it counts here and not
/// for the next write. (the state lock is held for that; nobody takes it while holding the mailbox)
/// An engine call changes the state first and asks second: between the two, the update is already in
/// this record and counts for the next one, so its time is never too short.
fn flush(
    writer: &Writer, force: bool, published: &mut PublishedPhases, asked: &mut Option<Instant>,
) -> Option<Flushed> {
    #[cfg(test)]
    {
        *writer.last_writer.lock().unwrap() = Some(std::thread::current().id());
    }
    let mut laps = Laps::start();
    let host_ram = read_proc_ram_gb();
    laps.lap(Part::HostMemory);
    let wall_s = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0.0, |d| d.as_secs_f64());
    let now_unix = wall_s as u64;

    let (payload, holder_note, hbm_used_bytes, phase, record, read) = {
        let mut st = writer.state.lock().unwrap_or_else(|e| e.into_inner());
        laps.lap(Part::State);
        let read = Instant::now();
        let t = st.origin.elapsed().as_secs_f64();
        if !force && (t - st.last_write_s) < 0.5 {
            return None;
        }
        st.last_write_s = t;
        let early = writer.lock_wake().asked.take();
        *asked = asked.or(early);

        let mut j = String::with_capacity(768);
        j.push_str("{\"schema\":1,\"engine\":");
        j.push_str(&json_quote(&st.engine));
        j.push_str(",\"engine_version\":");
        j.push_str(&json_quote(&st.version));
        j.push_str(",\"source\":");
        j.push_str(&json_quote(&st.source));
        j.push_str(",\"owner\":");
        j.push_str(&json_quote(&st.owner));
        j.push_str(&format!(
            ",\"pid\":{},\"ts\":{:.3},\"phase\":",
            st.pid, wall_s
        ));
        j.push_str(&json_quote(&st.phase));
        if !published.is_empty() {
            j.push_str(",\"published\":{");
            for (i, (phase, p)) in published.iter().enumerate() {
                if i > 0 {
                    j.push(',');
                }
                j.push_str(&format!(
                    "{}:{{\"ts\":{:.3},\"request_seq\":{},\"gen_tokens\":{}}}",
                    json_quote(phase), p.ts, p.request_seq, p.gen_tokens
                ));
            }
            j.push('}');
        }
        if let Some(p) = progress_at_s() {
            j.push_str(&format!(",\"progress_at\":{p:.3}"));
        }
        if let Some((since, what)) = oldest_busy() {
            j.push_str(&format!(",\"busy_since\":{since:.3},\"busy\":"));
            j.push_str(&json_quote(&what));
        }

        if !st.model.is_empty() {
            j.push_str(",\"model\":");
            j.push_str(&json_quote(&st.model));
        }
        if !st.method.is_empty() {
            j.push_str(",\"method\":");
            j.push_str(&json_quote(&st.method));
        }

        match st.prompt_tokens {
            Some(p) => j.push_str(&format!(",\"prompt_tokens\":{p}")),
            None => j.push_str(",\"prompt_tokens\":null"),
        }
        j.push_str(&format!(
            ",\"prompt_cached\":{},\"gen_tokens\":{}",
            st.prompt_cached, st.gen_tokens
        ));
        match st.prompt_tokens {
            Some(p) => j.push_str(&format!(",\"context_pos\":{}", st.context_pos_now(p))),
            None => j.push_str(",\"context_pos\":null"),
        }

        j.push_str(&format!(
            ",\"decode_tok_s\":{},\"decode_tok_s_run\":{},\"ttft_ms\":{}",
            json_opt_f64(st.rate, 2),
            json_opt_f64(st.rate_run, 2),
            json_opt_f64(st.ttft_ms, 1),
        ));
        j.push_str(&format!(
            ",\"tok_per_launch\":{},\"ms_per_launch\":{},\"accept_rate\":{}",
            json_opt_f64(st.tok_per_launch, 3),
            json_opt_f64(st.ms_per_launch, 2),
            json_opt_f64(st.accept_rate, 3),
        ));
        let running = if matches!(st.phase.as_str(), "prefill" | "decode") {
            st.lanes.as_ref().map_or(1, |l| l.running)
        } else { 0 };
        if let Some(l) = &st.lanes {
            j.push_str(&format!(",\"lane_session\":{}", l.joined));
        }
        j.push_str(&format!(",\"requests_running\":{running}"));
        st.push_lifecycle_fields(&mut j);

        if let Some(h) = st.hbm_gb {
            j.push_str(&format!(
                ",\"hbm\":{{\"weights_gb\":{},\"kv_gb\":{},\"state_gb\":{},\"scratch_gb\":{},\"other_gb\":{}}}",
                json_opt_f64(Some(h[0]), 3),
                json_opt_f64(Some(h[1]), 3),
                json_opt_f64(Some(h[2]), 3),
                json_opt_f64(Some(h[3]), 3),
                json_opt_f64(Some(h[4]), 3),
            ));
            if !st.hbm_detail.is_empty() {
                j.push_str(",\"hbm_detail\":");
                j.push_str(&st.hbm_detail);
            }
            if !st.hbm_kinds.is_empty() {
                j.push_str(",\"hbm_kinds\":");
                j.push_str(&st.hbm_kinds);
            }
        }
        if let Some(s) = st.sram_mib {
            j.push_str(&format!(
                ",\"sram\":{{\"used_mib\":{},\"capacity_mib\":{}}}",
                json_opt_f64(Some(s[0]), 1),
                json_opt_f64(Some(s[1]), 1),
            ));
        }
        if !st.sources.is_empty() {
            j.push_str(",\"sources\":");
            j.push_str(&st.sources);
        }
        if let Some(hr) = host_ram {
            j.push_str(&format!(
                ",\"host_ram\":{{\"rss_gb\":{},\"anon_gb\":{},\"file_gb\":{},\"shmem_gb\":{},\"swap_gb\":{},\"parts\":{{",
                json_opt_f64(hr[0], 3),
                json_opt_f64(hr[1], 3),
                json_opt_f64(hr[2], 3),
                json_opt_f64(hr[3], 3),
                json_opt_f64(hr[4], 3),
            ));
            let media = crate::hostmem::media_held();
            let media = (media > 0).then(|| ("pictures and clips of the requests", media as f64 / 1e9, false));
            let parts = st.host_parts.iter().map(|(k, &(gb, file_backed))| (k.as_str(), gb, file_backed));
            for (idx, (k, gb, file_backed)) in parts.chain(media).enumerate() {
                if idx > 0 {
                    j.push(',');
                }
                j.push_str(&format!(
                    "{}:{{\"gb\":{},\"file\":{}}}",
                    json_quote(k),
                    json_opt_f64(Some(gb), 3),
                    if file_backed { "true" } else { "false" }
                ));
            }
            j.push_str("}}");
        }
        if !st.profile.is_empty() {
            j.push_str(",\"profile\":");
            j.push_str(&st.profile);
        }
        j.push_str(",\"notes\":");
        j.push_str(&json_quote(&st.notes));
        j.push_str("}\n");

        let model_label = if st.model.is_empty() {
            st.engine.as_str()
        } else {
            st.model.as_str()
        };
        let note_line = if st.notes.is_empty() {
            format!("{model_label} ({})", st.phase)
        } else {
            format!("{model_label} ({}: {})", st.phase, st.notes)
        };
        let progress_line = if st.notes.is_empty() {
            st.phase.clone()
        } else {
            format!("{}: {}", st.phase, st.notes)
        };
        let progress_line = st.progress_text().unwrap_or(progress_line);
        let holder = writer.holder_path.is_some().then(|| {
            (
                note_line.replace('\n', " "),
                progress_line.replace('\n', " "),
            )
        });

        let record = Published { ts: wall_s, request_seq: st.req_seq, gen_tokens: st.gen_tokens };
        (j, holder, st.hbm_used_bytes, st.phase.clone(), record, read)
    };
    laps.lap(Part::Text);

    // Publish the machine copy first, even when the optional job destination fails.
    let primary = publish(
        &writer.path, &writer.tmp_path, &payload, &mut laps, [Part::Create, Part::Write, Part::Rename],
    ).err();
    let placed = primary.is_none().then(Instant::now);
    // TODO(proof #1217): a phase is listed only after a record in that phase replaced the live one.
    if primary.is_none() {
        published.insert(phase, record);
    }
    let copy = writer.job_copy.as_ref().and_then(|(path, tmp)| publish(path, tmp, &payload, &mut laps, [Part::JobCopy; 3]).err());
    #[cfg(test)]
    writer.note_path_written_for_test();

    let lock_dir = writer.lock_dir.as_ref().filter(|_| !writer.detached.load(Ordering::Acquire));
    if let (Some(dir), Some(hp), Some(ht), Some((note, progress))) = (
        lock_dir,
        &writer.holder_path,
        &writer.holder_tmp_path,
        holder_note,
    ) {
        note_holder(dir, hp, ht, writer.card_owner.as_deref(), &note, &progress);
        laps.lap(Part::Holder);
    }

    write_device_memory(writer, hbm_used_bytes, now_unix);
    laps.lap(Part::DeviceMemory);
    Some(Flushed { errors: [primary, copy], split: laps.end(), ts: wall_s, read, placed })
}

/// The file in memory that names the device memory in use, unless the engine let go of it.
fn write_device_memory(writer: &Writer, used_bytes: Option<u64>, now_unix: u64) {
    if let (Some(shm_path), Some(used_bytes)) = (&writer.shm_path, used_bytes) {
        let _access = writer.shm_access.lock().unwrap_or_else(|e| e.into_inner());
        if writer.detached.load(Ordering::Acquire) {
            return;
        }
        let mut shm_buf = [0u8; 24];
        shm_buf[0..8].copy_from_slice(&1u64.to_ne_bytes());
        shm_buf[8..16].copy_from_slice(&now_unix.to_ne_bytes());
        shm_buf[16..24].copy_from_slice(&used_bytes.to_ne_bytes());
        if let Ok(mut f) = fs::OpenOptions::new()
            .create(true)
            .write(true)
            .truncate(true)
            .open(shm_path)
        {
            let _ = f.write_all(&shm_buf);
            let _ = fs::set_permissions(shm_path, fs::Permissions::from_mode(0o644));
        }
    }
}

/// `parts`: what the time to create, to write and to rename the file counts as.
fn publish(path: &Path, tmp: &Path, payload: &str, laps: &mut Laps, parts: [Part; 3]) -> io::Result<()> {
    let created = fs::File::create_new(tmp);
    if let Ok(file) = &created {
        let _ = file.set_permissions(fs::Permissions::from_mode(0o666));
    }
    laps.lap(parts[0]);
    let mut file = created?;
    let written = file.write_all(payload.as_bytes());
    laps.lap(parts[1]);
    let result = written.and_then(|()| fs::rename(tmp, path));
    if result.is_err() {
        let _ = fs::remove_file(tmp);
    }
    drop(file);
    laps.lap(parts[2]);
    result
}
