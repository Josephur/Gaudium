//! The weights of a Direct load on their way to the card.
//!
//! Three parts work at the same time. A producer thread walks the weights of a family and says how
//! the bytes of each are made. A pool of threads makes them, in pieces, each in a buffer of its own.
//! The thread that owns the session sends the pieces, in the order in which the producer named
//! them, so what the card receives does not depend on the number of threads.
//!
//! The host memory is bounded: a load has a fixed number of buffers, a piece holds one from the
//! moment it is named until it is on the card, and the producer waits while there is none. They are
//! pinned memory of the session, which the card reads itself. A session without room for them
//! copies ordinary ones to its own transfer buffer.
use super::{check_stop, UPLOAD_CHUNK};
use crate::engine::fp8_onescale::Codes;
use crate::engine::shared::lease::Lease;
use crate::live_report::{LiveReporter, WeightUpload};
use crate::safetensors::{advise_dontneed, advise_sequential};
use crate::synapse::upload::{cold_mapping, read_file_parallel};
use g2cf_exec::{
    arena::{Span, CACHE_LINE},
    runtime::dag::{DagSession, ResidentBuffer, UploadBuffer},
};
use std::{
    borrow::Cow,
    collections::VecDeque,
    sync::{
        atomic::{AtomicBool, Ordering},
        mpsc::{channel, Receiver, Sender, TryRecvError},
        Arc, Condvar, Mutex, OnceLock,
    },
    thread,
    time::{Duration, Instant},
};

type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;
/// A buffer whose first bytes are a piece, or why it could not be made.
type Filled = std::result::Result<WorkBuf, String>;

#[cfg(not(all(target_os = "linux", target_arch = "x86_64")))]
type WorkBuf = Buffer;

/// Packing handle shared by plain Cargo and native OpenRattle builds on Linux x86-64: keeps
/// `Buffer` (including `Buffer::Pinned(UploadBuffer)`) on the card-owner thread so a parked
/// packing worker never strands a pinned upload buffer and blocks `DagSession::drop()` from
/// freeing DMA mappings and closing the card.
// TODO(rusty-bends-overhaul): each `idx` is held exclusively by at most one thread at a time,
// and its backing `Buffer` lives in `run_with`'s `slots` until every spawned thread has exited
// or is confirmed permanently parked (`panic_guard::is_parked`).
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
struct WorkBuf {
    idx: usize,
    ptr: *mut u8,
    len: usize,
    long: Option<Vec<u8>>,
}

// SAFETY: see `WorkBuf` invariant above; each `idx` has a single exclusive holder at any instant.
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
unsafe impl Send for WorkBuf {}

#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
impl WorkBuf {
    fn bytes_len(&self) -> usize {
        self.long.as_ref().map_or(self.len, Vec::len)
    }

    fn bytes_mut(&mut self) -> &mut [u8] {
        if let Some(v) = &mut self.long {
            v
        } else {
            // SAFETY: exclusive ownership of slot `self.idx` while `run_with` keeps `slots` live.
            unsafe { std::slice::from_raw_parts_mut(self.ptr, self.len) }
        }
    }
}

#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
enum RecvStop {
    Disconnected,
    Stopped(String),
}

#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
fn recv_or_stop<T>(rx: &Receiver<T>) -> std::result::Result<T, RecvStop> {
    use std::sync::mpsc::RecvTimeoutError;
    match rx.try_recv() {
        Ok(v) => return Ok(v),
        Err(TryRecvError::Disconnected) => return Err(RecvStop::Disconnected),
        Err(TryRecvError::Empty) => {}
    }
    loop {
        if let Err(e) = check_stop() {
            return Err(RecvStop::Stopped(e));
        }
        if crate::panic_guard::hit().is_some() {
            return Err(RecvStop::Stopped(super::STOPPED.into()));
        }
        match rx.recv_timeout(Duration::from_millis(20)) {
            Ok(v) => return Ok(v),
            Err(RecvTimeoutError::Timeout) => {}
            Err(RecvTimeoutError::Disconnected) => return Err(RecvStop::Disconnected),
        }
    }
}

/// Host memory for one piece.
pub(crate) enum Buffer {
    Heap(Vec<u8>),
    Pinned(UploadBuffer),
    /// Memory of its own for a piece longer than the buffer it holds back.
    Long(Vec<u8>, Box<Buffer>),
}

impl Buffer {
    fn bytes(&self) -> &[u8] {
        match self {
            Self::Heap(v) | Self::Long(v, _) => v,
            Self::Pinned(b) => b,
        }
    }

    fn bytes_mut(&mut self) -> &mut [u8] {
        match self {
            Self::Heap(v) | Self::Long(v, _) => v,
            Self::Pinned(b) => b,
        }
    }

    /// What the next piece can have once this one is on the card.
    fn again(self) -> Self {
        match self {
            Self::Long(_, held) => *held,
            other => other,
        }
    }
}

/// The flag and the variable for the number of threads that make weights. The flag stores a
/// process-local override once a real command begins, and launched workers and recursive child
/// processes receive [`ENV`] explicitly without mutating the parent process environment.
pub const FLAG: &str = "--load-threads";
pub const ENV: &str = "GAUDIUM_LOAD_THREADS";
/// More threads than this wait for the one that sends.
const MAX_THREADS: usize = 32;
/// Explicit bounds accepted by [`FLAG`] and [`ENV`].
const MIN_CONFIGURED: usize = 1;
const MAX_CONFIGURED: usize = 256;
/// Pieces that are finished or on their way beside those the threads work on.
const SPARE: usize = 4;
/// Bytes of a pinned buffer. The card reads three at a time.
const PINNED: usize = 2 << 20;
/// What a file is read by past the page cache.
const BLOCK: usize = 4096;

static CONFIGURED: OnceLock<usize> = OnceLock::new();

/// Takes `--load-threads <n>` from the front of `args` without modifying process state.
///
/// Call [`configure`] only once a real command starts.
pub fn take_flag(args: &mut Vec<String>) -> std::result::Result<Option<usize>, String> {
    if args.get(1).map(String::as_str) != Some(FLAG) {
        return Ok(None);
    }
    let n = parse(FLAG, args.get(2).ok_or_else(|| format!("{FLAG} needs a number of threads"))?)?;
    args.drain(1..3);
    Ok(Some(n))
}

/// Applies a validated `--load-threads <n>` override once a real command begins.
///
/// Never mutates the process environment; child processes inherit [`ENV`] explicitly through
/// [`child_env`] and [`inherited_env`].
// TODO(rusty-bends-overhaul): a stored Direct load thread override is always within 1..=256
// and never mutates the process environment after startup.
pub fn configure(threads: usize) -> std::result::Result<(), String> {
    if !(MIN_CONFIGURED..=MAX_CONFIGURED).contains(&threads) {
        return Err(format!("{FLAG} expects {MIN_CONFIGURED} to {MAX_CONFIGURED} threads, got '{threads}'"));
    }
    let _ = CONFIGURED.set(threads);
    Ok(())
}

/// Explicit thread override configured in this process via [`configure`], if any.
pub fn configured() -> Option<usize> {
    CONFIGURED.get().copied()
}

/// Explicit [`ENV`] entry to pass to launched workers and recursive child processes when
/// `--load-threads` was configured in this process. When `None`, child commands inherit any
/// ordinary [`ENV`] from the parent environment unchanged.
pub(crate) fn child_env() -> Option<(&'static str, String)> {
    configured().map(|n| (ENV, n.to_string()))
}

/// Effective [`ENV`] value for an environment-cleared worker (`direct_worker`), preserving
/// explicit `--load-threads` precedence over ordinary environment imports.
pub(crate) fn inherited_env() -> Option<std::ffi::OsString> {
    inherited_env_with(configured(), std::env::var_os(ENV))
}

fn inherited_env_with(
    override_threads: Option<usize>,
    env_var: Option<std::ffi::OsString>,
) -> Option<std::ffi::OsString> {
    override_threads
        .map(|n| std::ffi::OsString::from(n.to_string()))
        .or(env_var)
}

fn parse(what: &str, value: &str) -> std::result::Result<usize, String> {
    let n = value
        .trim()
        .parse()
        .ok()
        .filter(|n| (MIN_CONFIGURED..=MAX_CONFIGURED).contains(n));
    n.ok_or_else(|| format!("{what} expects {MIN_CONFIGURED} to {MAX_CONFIGURED} threads, got '{value}'"))
}

fn resolve_override(
    override_threads: Option<usize>,
    env_var: Option<std::ffi::OsString>,
) -> std::result::Result<Option<usize>, String> {
    if let Some(n) = override_threads {
        return Ok(Some(n));
    }
    match env_var {
        Some(v) => {
            let text = v.to_str().ok_or_else(|| {
                format!("{ENV} expects {MIN_CONFIGURED} to {MAX_CONFIGURED} threads, got non-UTF-8 value")
            })?;
            parse(ENV, text).map(Some)
        }
        None => Ok(None),
    }
}

/// Threads that make the weights of a load, for [`in_memory`]: a load refuses a number it cannot read.
pub(crate) fn load_threads() -> usize {
    threads().unwrap_or(MAX_THREADS)
}

/// The most bytes of weights that are named to a [`Pool`] of `threads` threads and not on the card yet.
fn under_way(threads: usize) -> u64 {
    ((threads + SPARE) * UPLOAD_CHUNK) as u64
}

/// The most host memory a load takes to send weights, however few they are and whatever they are made
/// from: its ordinary buffers ([`heap`]; the pinned ones it has instead where it can are fewer bytes),
/// and in each thread, the producer's included, the blocks of a file that is not in memory ([`read`]).
// TODO(rusty-bends-overhaul): never below the buffers and blocks that are alive at one moment.
pub(crate) fn sending(threads: usize) -> u64 {
    under_way(threads) + ((threads + 1) * (UPLOAD_CHUNK + BLOCK)) as u64
}

/// The host memory of a load that makes the weights `all` one behind the other and hands them to a
/// [`Pool`] of `threads` threads, each as `[bytes it has until its last piece is on the card, bytes it
/// takes beside them while it is made]`; with the memory it sends them through ([`sending`]).
// TODO(rusty-bends-overhaul): never below the bytes of the weights that are alive at one moment.
pub(crate) fn in_memory(all: impl IntoIterator<Item = [u64; 2]>, threads: usize) -> u64 {
    let [mut total, mut largest, mut second, mut making] = [0u64; 4];
    for [bytes, beside] in all {
        (total, largest, second, making) = (total + bytes, largest.max(bytes), second.max(bytes.min(largest)), making.max(beside));
    }
    // (the one being made, and one of which only the last piece is under way)
    total.min(largest + second + under_way(threads)) + making + sending(threads)
}

/// Fair thread count for one loader when `world_size` parallel card loaders share the host with
/// other jobs. Honors `--load-threads` and `GAUDIUM_LOAD_THREADS` when explicitly set; otherwise
/// caps each loader at a fair share of its allowed CPUs (at most 12 threads/card, e.g. 48/160
/// total across 4 cards). When the process is already restricted by a cgroup/cpuset to a small
/// fraction of the machine (e.g. a per-card slice), avoids dividing that private slice a second
/// time by `world_size`.
pub(crate) fn fair_threads_for_stages(world_size: usize) -> std::result::Result<usize, String> {
    fair_threads_for_stages_with(
        configured(),
        std::env::var_os(ENV),
        world_size,
        || {
            let avail = thread::available_parallelism().map_or(8, |n| n.get());
            let host = host_cpu_count().unwrap_or(avail).max(avail);
            (avail, host)
        },
    )
}

fn fair_threads_for_stages_with(
    override_threads: Option<usize>,
    env_var: Option<std::ffi::OsString>,
    world_size: usize,
    cpus: impl FnOnce() -> (usize, usize),
) -> std::result::Result<usize, String> {
    if let Some(n) = resolve_override(override_threads, env_var)? {
        return Ok(n);
    }
    let (avail, host) = cpus();
    Ok(fair_thread_budget_with_host(avail, host, world_size))
}

#[cfg(unix)]
fn host_cpu_count() -> Option<usize> {
    // SAFETY: `sysconf(_SC_NPROCESSORS_CONF)` is thread-safe and reads OS CPU topology.
    let n = unsafe { libc_sysconf(SC_NPROCESSORS_CONF) };
    usize::try_from(n).ok().filter(|&v| v > 0)
}

#[cfg(not(unix))]
fn host_cpu_count() -> Option<usize> {
    None
}

#[cfg(unix)]
const SC_NPROCESSORS_CONF: i32 = 83;

#[cfg(unix)]
unsafe extern "C" {
    #[link_name = "sysconf"]
    fn libc_sysconf(name: i32) -> std::ffi::c_long;
}

/// Pure thread budget helper for [`fair_threads_for_stages`] when all stages share `avail_cpus`.
// TODO(rusty-bends-overhaul): `1 <= fair_thread_budget(avail, stages) <= 12` and
// `stages * fair_thread_budget(avail, stages) <= max(avail, stages)`.
#[cfg(test)]
pub(crate) fn fair_thread_budget(avail_cpus: usize, world_size: usize) -> usize {
    fair_thread_budget_with_host(avail_cpus, avail_cpus, world_size)
}

/// Pure thread budget helper distinguishing a full-host cpuset (`avail == host`) from a pre-sliced
/// per-card cpuset (`avail * stages <= host`).
pub(crate) fn fair_thread_budget_with_host(
    avail_cpus: usize,
    host_cpus: usize,
    world_size: usize,
) -> usize {
    let avail = avail_cpus.max(1);
    let host = host_cpus.max(avail);
    let stages = world_size.max(1);
    // If this process is already confined to a slice <= host / stages (e.g. 20 of 160 CPUs per card),
    // treat `avail` as this stage's own share rather than dividing by `stages` twice.
    if stages > 1 && avail.saturating_mul(stages) <= host {
        (avail * 3 / 4).clamp(1, 12)
    } else {
        (avail / (stages * 2)).clamp(1, 12)
    }
}

/// Threads that make weights: the number asked for, else one less than the cores this process may
/// use, as one thread sends.
fn threads() -> std::result::Result<usize, String> {
    threads_with(configured(), std::env::var_os(ENV), || {
        thread::available_parallelism().map_or(4, |n| n.get())
    })
}

fn threads_with(
    override_threads: Option<usize>,
    env_var: Option<std::ffi::OsString>,
    avail: impl FnOnce() -> usize,
) -> std::result::Result<usize, String> {
    if let Some(n) = resolve_override(override_threads, env_var)? {
        return Ok(n);
    }
    Ok(avail().saturating_sub(1).clamp(1, MAX_THREADS))
}

/// Bytes a weight is made from, kept until its last piece is.
pub(crate) enum Source<'env> {
    Borrowed(&'env [u8]),
    /// A slice of a mapped file, whose pages leave this process when the weight is done.
    Mapped(Mapping<'env>),
    Owned(Vec<u8>),
    Codes(Codes),
}

pub(crate) struct Mapping<'env>(&'env [u8]);

impl Drop for Mapping<'_> {
    fn drop(&mut self) {
        advise_dontneed(self.0);
    }
}

impl<'env> Source<'env> {
    /// `bytes` must be a slice of a file mapping: the pages of other memory would be lost.
    pub(crate) fn mapped(bytes: &'env [u8]) -> Self {
        advise_sequential(bytes);
        Self::Mapped(Mapping(bytes))
    }

    pub(crate) fn bytes(&self) -> &[u8] {
        match self {
            Self::Borrowed(b) => b,
            Self::Mapped(m) => m.0,
            Self::Owned(v) => v,
            Self::Codes(c) => c.as_bytes(),
        }
    }
}

impl<'env> From<Cow<'env, [u8]>> for Source<'env> {
    fn from(c: Cow<'env, [u8]>) -> Self {
        match c {
            Cow::Borrowed(b) => Self::Borrowed(b),
            Cow::Owned(v) => Self::Owned(v),
        }
    }
}

impl<'env> From<&'env [u8]> for Source<'env> {
    fn from(b: &'env [u8]) -> Self {
        Self::Borrowed(b)
    }
}

impl From<Vec<u8>> for Source<'_> {
    fn from(v: Vec<u8>) -> Self {
        Self::Owned(v)
    }
}

impl From<Codes> for Source<'_> {
    fn from(c: Codes) -> Self {
        Self::Codes(c)
    }
}

/// Copies `src` to `out`. The whole blocks of a file that is not in memory are read past the page
/// cache, which takes them from the drive at about twice the rate of page faults.
pub(crate) fn read(src: &[u8], out: &mut [u8]) {
    let cold = cold_mapping(src).and_then(|(file, at)| {
        let lead = at.next_multiple_of(BLOCK as u64) - at;
        let len = src.len().checked_sub(lead as usize)? / BLOCK * BLOCK;
        let mut blocks = vec![0u8; len + BLOCK];
        let start = blocks.as_ptr().align_offset(BLOCK);
        read_file_parallel(&file, at + lead, blocks.get_mut(start..start + len)?, 1).ok()?.then_some((lead as usize, start, len, blocks))
    });
    match cold {
        // TODO(rusty-bends-overhaul): lead, whole blocks and tail cover `src` once.
        Some((lead, start, len, blocks)) => {
            out[..lead].copy_from_slice(&src[..lead]);
            out[lead..lead + len].copy_from_slice(&blocks[start..start + len]);
            out[lead + len..].copy_from_slice(&src[lead + len..]);
        }
        None => out.copy_from_slice(src),
    }
}

type Fill<'env> = Box<dyn FnOnce(&mut [u8]) -> std::result::Result<(), String> + Send + 'env>;
type Task<'env> = Box<dyn FnOnce() + Send + 'env>;

struct Job<'env> {
    fill: Fill<'env>,
    bytes: usize,
    buffer: WorkBuf,
    done: Sender<Filled>,
}

struct WorkQueue<'env> {
    pieces: VecDeque<Job<'env>>,
    tasks: VecDeque<Task<'env>>,
    closed: bool,
}

enum WorkItem<'env> {
    Piece(Job<'env>),
    Task(Task<'env>),
}

struct SharedQueue<'env> {
    state: Mutex<WorkQueue<'env>>,
    cv: Condvar,
    aborted: AtomicBool,
}

impl<'env> SharedQueue<'env> {
    fn new() -> Self {
        Self {
            state: Mutex::new(WorkQueue {
                pieces: VecDeque::new(),
                tasks: VecDeque::new(),
                closed: false,
            }),
            cv: Condvar::new(),
            aborted: AtomicBool::new(false),
        }
    }

    fn push_piece(&self, job: Job<'env>) -> std::result::Result<(), &'static str> {
        let mut q = self.state.lock().map_err(|_| GONE)?;
        if q.closed || self.aborted.load(Ordering::Acquire) {
            return Err(GONE);
        }
        q.pieces.push_back(job);
        self.cv.notify_one();
        Ok(())
    }

    fn push_task(&self, task: Task<'env>) -> std::result::Result<(), &'static str> {
        let mut q = self.state.lock().map_err(|_| GONE)?;
        if q.closed || self.aborted.load(Ordering::Acquire) {
            return Err(GONE);
        }
        q.tasks.push_back(task);
        self.cv.notify_one();
        Ok(())
    }

    fn close(&self, drop_queued_tasks: bool, abort_and_drop_pieces: bool) {
        if abort_and_drop_pieces {
            self.aborted.store(true, Ordering::Release);
        }
        let (dropped_tasks, dropped_pieces) = {
            let mut q = self.state.lock().unwrap_or_else(|e| e.into_inner());
            q.closed = true;
            let tasks = if drop_queued_tasks {
                std::mem::take(&mut q.tasks)
            } else {
                VecDeque::new()
            };
            let pieces = if abort_and_drop_pieces {
                std::mem::take(&mut q.pieces)
            } else {
                VecDeque::new()
            };
            self.cv.notify_all();
            (tasks, pieces)
        };
        drop((dropped_tasks, dropped_pieces));
    }
}

/// RAII unwind-safe shutdown guard installed BEFORE the first worker thread is spawned.
/// Guarantees parked workers are always woken, queued closures dropped, and (on Linux x86-64)
/// every tracked worker exited or confirmed permanently parked before `queue` leaves scope.
#[cfg(not(all(target_os = "linux", target_arch = "x86_64")))]
struct PoolCloseGuard<'a, 'env> {
    queue: &'a SharedQueue<'env>,
    /// `Some(drop_queued_tasks)` on normal return of `f(&pool)`; `None` on unwind or spawn error.
    normal_drop_tasks: Option<bool>,
}

#[cfg(not(all(target_os = "linux", target_arch = "x86_64")))]
impl Drop for PoolCloseGuard<'_, '_> {
    fn drop(&mut self) {
        match self.normal_drop_tasks {
            Some(drop_tasks) => self.queue.close(drop_tasks, false),
            None => self.queue.close(true, true),
        }
    }
}

// TODO(rusty-bends-overhaul): `PoolTrackerGuard` closes `queue` and waits for every started worker
// slot to finish or park before `queue` leaves scope, on both normal return and unwind.
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
struct PoolTrackerGuard<'a, 'env> {
    queue: &'a SharedQueue<'env>,
    tracker: &'a crate::panic_guard::ParkTracker,
    spawned: Vec<usize>,
    /// `Some(drop_queued_tasks)` on normal return of `f(&pool)`; `None` on unwind or spawn error.
    normal_drop_tasks: Option<bool>,
    any_parked: &'a mut bool,
}

#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
impl Drop for PoolTrackerGuard<'_, '_> {
    fn drop(&mut self) {
        match self.normal_drop_tasks {
            Some(drop_tasks) => self.queue.close(drop_tasks, false),
            None => self.queue.close(true, true),
        }
        *self.any_parked = self.tracker.wait_slots(&self.spawned);
    }
}

/// Handle to a batch of host compute tasks submitted onto a [`Pool`]'s shared worker set.
/// Dropping the handle before [`Self::join`] cancels any unstarted queued tasks immediately.
pub(crate) struct TaskGroup<T> {
    receivers: Vec<Receiver<std::result::Result<T, String>>>,
    cancelled: Arc<AtomicBool>,
    done: bool,
}

impl<T> TaskGroup<T> {
    pub(crate) fn join(mut self) -> std::result::Result<Vec<T>, String> {
        let mut out = Vec::with_capacity(self.receivers.len());
        for rx in &self.receivers {
            #[cfg(not(all(target_os = "linux", target_arch = "x86_64")))]
            let got = rx.recv().map_err(|_| "a worker task ended before returning its result".to_string());
            #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
            let got = match recv_or_stop(rx) {
                Ok(v) => Ok(v),
                Err(RecvStop::Stopped(e)) => Err(e),
                Err(RecvStop::Disconnected) => Err("a worker task ended before returning its result".into()),
            };
            match got {
                Ok(Ok(val)) => out.push(val),
                Ok(Err(e)) | Err(e) => {
                    self.cancelled.store(true, Ordering::Release);
                    return Err(e);
                }
            }
        }
        self.done = true;
        Ok(out)
    }
}

impl<T> Drop for TaskGroup<T> {
    fn drop(&mut self) {
        if !self.done {
            self.cancelled.store(true, Ordering::Release);
        }
    }
}

/// A piece of the weight `name`: the bytes at `part` of its place `whole`.
pub(crate) struct Piece {
    pub name: Arc<str>,
    pub whole: Span,
    pub part: Span,
    data: Receiver<Filled>,
}

/// The producer's end: where it names pieces, and the buffers for them.
pub(crate) struct Link {
    pieces: Sender<Piece>,
    free: Receiver<WorkBuf>,
    /// Bytes of a buffer.
    chunk: usize,
    threads: usize,
    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    tracker: Arc<crate::panic_guard::ParkTracker>,
}

const GONE: &str = "the weight upload ended early";

impl Link {
    /// Runs `f` with the threads that make the weights it names. What the weights are made from
    /// has to outlive the call.
    // TODO(rusty-bends-overhaul): at most `self.threads` worker threads execute fill and compute
    // tasks simultaneously, every queued job/task closure drops before `pool` returns, and an
    // unwind or partial worker spawn failure always closes the queue before waiting for workers.
    pub(crate) fn pool<'env, R>(&self, f: impl FnOnce(&Pool<'_, 'env>) -> Result<R>) -> Result<R> {
        #[cfg(not(all(target_os = "linux", target_arch = "x86_64")))]
        {
            self.pool_with_spawner(
                |_idx, scope, task| {
                    thread::Builder::new()
                        .spawn_scoped(scope, task)
                        .map(|_| ())
                        .map_err(|e| format!("failed to start weight packing worker: {e}").into())
                },
                f,
            )
        }
        #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
        {
            self.pool_with_spawner(
                |_idx, tracker, task| {
                    // SAFETY: `PoolTrackerGuard::drop` waits on `tracker.wait_slots` before
                    // `queue` leaves scope; if the producer itself parks, `run_with`'s `wait_all`
                    // waits on the same `ParkTracker` before releasing `'env`.
                    unsafe { tracker.spawn(task) }
                        .map_err(|e| format!("failed to start weight packing worker: {e}").into())
                },
                f,
            )
        }
    }

    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    fn pool_with_spawner<'env, R>(
        &self,
        mut spawn_worker: impl for<'q> FnMut(
            usize,
            &Arc<crate::panic_guard::ParkTracker>,
            Box<dyn FnOnce() + Send + 'q>,
        ) -> Result<usize>,
        f: impl FnOnce(&Pool<'_, 'env>) -> Result<R>,
    ) -> Result<R> {
        let queue = SharedQueue::<'env>::new();
        let mut any_parked = false;
        let res = {
            let mut guard = PoolTrackerGuard {
                queue: &queue,
                tracker: &self.tracker,
                spawned: Vec::with_capacity(self.threads),
                normal_drop_tasks: None,
                any_parked: &mut any_parked,
            };
            let mut spawn_err: Option<Box<dyn std::error::Error>> = None;
            for idx in 0..self.threads {
                let q = &queue;
                match spawn_worker(idx, &self.tracker, Box::new(move || work(q))) {
                    Ok(slot) => guard.spawned.push(slot),
                    Err(e) => {
                        spawn_err = Some(e);
                        break;
                    }
                }
            }
            match spawn_err {
                Some(e) => Err(e),
                None => {
                    let pool = Pool { link: self, queue: &queue };
                    let res = f(&pool);
                    guard.normal_drop_tasks = Some(res.is_err());
                    res
                }
            }
        };
        if any_parked && res.is_ok() {
            return Err(check_stop()
                .err()
                .unwrap_or_else(|| "a thread that makes weights panicked".into())
                .into());
        }
        res
    }

    #[cfg(not(all(target_os = "linux", target_arch = "x86_64")))]
    fn pool_with_spawner<'env, R>(
        &self,
        mut spawn_worker: impl for<'scope, 'q> FnMut(
            usize,
            &'scope thread::Scope<'scope, 'q>,
            Box<dyn FnOnce() + Send + 'q>,
        ) -> Result<()>,
        f: impl FnOnce(&Pool<'_, 'env>) -> Result<R>,
    ) -> Result<R> {
        let queue = SharedQueue::<'env>::new();
        thread::scope(|s| {
            // Install the RAII close guard BEFORE spawning the first worker so that a failure
            // or panic during worker spawn or inside `f(&pool)` wakes already-started workers
            // before `thread::scope` joins them.
            let mut close_guard = PoolCloseGuard {
                queue: &queue,
                normal_drop_tasks: None,
            };
            for idx in 0..self.threads {
                let q = &queue;
                spawn_worker(idx, s, Box::new(move || work(q)))?;
            }
            let pool = Pool { link: self, queue: &queue };
            let res = f(&pool);
            close_guard.normal_drop_tasks = Some(res.is_err());
            res
        })
    }
}

fn work(shared: &SharedQueue<'_>) {
    loop {
        let item = {
            let mut q = match shared.state.lock() {
                Ok(g) => g,
                Err(_) => return,
            };
            loop {
                #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
                if crate::signals::term_requested() || crate::panic_guard::hit().is_some() {
                    return;
                }
                // Piece fills always run ahead of background compute tasks so PCIe DMA never
                // starves behind CPU lookahead work.
                if let Some(job) = q.pieces.pop_front() {
                    break WorkItem::Piece(job);
                }
                if let Some(task) = q.tasks.pop_front() {
                    break WorkItem::Task(task);
                }
                if q.closed {
                    return;
                }
                #[cfg(not(all(target_os = "linux", target_arch = "x86_64")))]
                {
                    q = match shared.cv.wait(q) {
                        Ok(g) => g,
                        Err(_) => return,
                    };
                }
                #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
                {
                    q = match shared.cv.wait_timeout(q, Duration::from_millis(20)) {
                        Ok((g, _)) => g,
                        Err(_) => return,
                    };
                }
            }
        };
        match item {
            WorkItem::Piece(Job { fill, bytes, mut buffer, done }) => {
                let made = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                    fill(&mut buffer.bytes_mut()[..bytes])
                }));
                let made = made.unwrap_or_else(|_| Err("a thread that makes weights panicked".into()));
                if made.is_err() {
                    shared.aborted.store(true, Ordering::Release);
                }
                if done.send(made.map(|()| buffer)).is_err() {
                    shared.aborted.store(true, Ordering::Release);
                }
            }
            WorkItem::Task(task) => {
                let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(task));
            }
        }
    }
}

/// Names the weights of a load, in the order in which the card gets them.
pub(crate) struct Pool<'p, 'env> {
    link: &'p Link,
    queue: &'p SharedQueue<'env>,
}

impl<'env> Pool<'_, 'env> {
    /// Worker thread budget (`--load-threads` / fair share) owned by this pool (`>= 1`).
    pub(crate) fn threads(&self) -> usize {
        self.link.threads.max(1)
    }

    /// Returns an error if the load was aborted (worker fill failure or owner disconnected) or
    /// a stop signal was requested.
    pub(crate) fn check_alive(&self) -> std::result::Result<(), String> {
        check_stop()?;
        if self.queue.aborted.load(Ordering::Acquire) {
            return Err(GONE.into());
        }
        Ok(())
    }

    /// Submits independent host compute tasks onto this pool's existing `self.threads` workers
    /// (zero extra OS threads). Tasks run behind ready piece fills and stop promptly on cancel,
    /// stop signal, or pool abort.
    pub(crate) fn submit_tasks<T: Send + 'static>(
        &self,
        tasks: Vec<Box<dyn FnOnce() -> std::result::Result<T, String> + Send + 'env>>,
    ) -> std::result::Result<TaskGroup<T>, String> {
        self.check_alive()?;
        let cancelled = Arc::new(AtomicBool::new(false));
        let mut receivers = Vec::with_capacity(tasks.len());
        for task in tasks {
            let (tx, rx) = channel();
            let cancelled_c = Arc::clone(&cancelled);
            let run: Task<'env> = Box::new(move || {
                if cancelled_c.load(Ordering::Acquire) {
                    let _ = tx.send(Err(GONE.into()));
                    return;
                }
                if let Err(e) = check_stop() {
                    let _ = tx.send(Err(e));
                    return;
                }
                let res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(task))
                    .unwrap_or_else(|_| Err("a worker task panicked".into()));
                if res.is_err() {
                    cancelled_c.store(true, Ordering::Release);
                }
                let _ = tx.send(res);
            });
            if let Err(e) = self.queue.push_task(run) {
                cancelled.store(true, Ordering::Release);
                return Err(e.into());
            }
            receivers.push(rx);
        }
        Ok(TaskGroup {
            receivers,
            cancelled,
            done: false,
        })
    }

    /// Maps `items` across this pool's existing `self.threads` workers (bounded to at most
    /// `self.threads` chunks; zero extra OS threads) and returns results in exact item order.
    pub(crate) fn par_try_map<I, O>(
        &self,
        items: Vec<I>,
        f: impl Fn(I) -> std::result::Result<O, String> + Send + Sync + 'env,
    ) -> std::result::Result<Vec<O>, String>
    where
        I: Send + 'env,
        O: Send + 'static,
    {
        if items.is_empty() {
            return Ok(Vec::new());
        }
        let n = items.len();
        let chunks = self.threads().min(n).max(1);
        let per = n.div_ceil(chunks);
        let f = Arc::new(f);
        let mut iter = items.into_iter();
        let mut tasks: Vec<Box<dyn FnOnce() -> std::result::Result<Vec<O>, String> + Send + 'env>> =
            Vec::with_capacity(chunks);
        for _ in 0..chunks {
            let batch: Vec<I> = iter.by_ref().take(per).collect();
            if batch.is_empty() {
                break;
            }
            let f_c = Arc::clone(&f);
            tasks.push(Box::new(move || {
                let mut out = Vec::with_capacity(batch.len());
                for item in batch {
                    check_stop()?;
                    out.push(f_c(item)?);
                }
                Ok(out)
            }));
        }
        let parts = self.submit_tasks(tasks)?.join()?;
        let mut out = Vec::with_capacity(n);
        for part in parts {
            out.extend(part);
        }
        Ok(out)
    }

    fn piece(&self, name: &Arc<str>, whole: Span, at: u64, bytes: usize) -> Result<(WorkBuf, Sender<Filled>)> {
        self.check_alive()?;
        #[cfg(not(all(target_os = "linux", target_arch = "x86_64")))]
        let buffer = {
            let mut buffer = self.link.free.recv().map_err(|_| GONE)?;
            if bytes > buffer.bytes().len() {
                buffer = Buffer::Long(vec![0; bytes], Box::new(buffer));
            }
            buffer
        };
        #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
        let buffer = {
            let mut buffer = match recv_or_stop(&self.link.free) {
                Ok(b) => b,
                Err(RecvStop::Stopped(e)) => return Err(e.into()),
                Err(RecvStop::Disconnected) => return Err(GONE.into()),
            };
            if bytes > buffer.bytes_len() {
                buffer.long = Some(vec![0; bytes]);
            }
            buffer
        };
        let (done, data) = channel();
        let part = whole.subspan(at, bytes as u64)?;
        self.link.pieces.send(Piece { name: name.clone(), whole, part, data }).map_err(|_| GONE)?;
        Ok((buffer, done))
    }

    /// The weight at `dst`, made by `fill(at, out)` in pieces `out` that start at byte `at` of it.
    /// Every piece but the last is a whole number of `step` bytes.
    // TODO(rusty-bends-overhaul): the pieces cover `dst` once, in order, each at a multiple of
    // `step`, and none is longer than a buffer or, where a step is, than one step.
    pub(crate) fn pack(
        &self,
        name: &str,
        dst: Span,
        step: usize,
        fill: impl Fn(usize, &mut [u8]) -> std::result::Result<(), String> + Send + Sync + 'env,
    ) -> Result<()> {
        if step == 0 || step > UPLOAD_CHUNK {
            return Err(format!("{name}: rows of {step} bytes do not fit an upload piece").into());
        }
        let (name, fill) = (Arc::<str>::from(name), Arc::new(fill));
        let (size, total) = ((self.link.chunk / step).max(1) * step, usize::try_from(dst.bytes())?);
        for at in (0..total).step_by(size) {
            let bytes = size.min(total - at);
            let (buffer, done) = self.piece(&name, dst, at as u64, bytes)?;
            let (name, fill) = (name.clone(), fill.clone());
            let fill = Box::new(move |out: &mut [u8]| fill(at, out).map_err(|e| format!("{name}: {e}")));
            self.queue.push_piece(Job { fill, bytes, buffer, done })?;
        }
        Ok(())
    }

    /// The weight at `dst`, which is `src` as it is.
    pub(crate) fn copy(&self, name: &str, dst: Span, src: impl Into<Source<'env>>) -> Result<()> {
        let src = src.into();
        fits(name, dst, src.bytes())?;
        self.pack(name, dst, 1, move |at, out| {
            read(&src.bytes()[at..][..out.len()], out);
            Ok(())
        })
    }

    /// As [`Self::copy`] for bytes that do not outlive the call: this thread copies them.
    pub(crate) fn copy_now(&self, name: &str, dst: Span, src: &[u8]) -> Result<()> {
        fits(name, dst, src)?;
        let name = Arc::from(name);
        let chunk = self.link.chunk;
        for (i, part) in src.chunks(chunk).enumerate() {
            let (mut buffer, done) = self.piece(&name, dst, (i * chunk) as u64, part.len())?;
            read(part, &mut buffer.bytes_mut()[..part.len()]);
            done.send(Ok(buffer)).map_err(|_| GONE)?;
        }
        Ok(())
    }

    /// Zeros at `dst`.
    pub(crate) fn zeros(&self, name: &str, dst: Span) -> Result<()> {
        self.pack(name, dst, 1, |_, out| {
            out.fill(0);
            Ok(())
        })
    }
}

fn fits(name: &str, dst: Span, src: &[u8]) -> Result<()> {
    if src.len() as u64 == dst.bytes() {
        return Ok(());
    }
    Err(format!("{name}: {} bytes for a place of {}", src.len(), dst.bytes()).into())
}

/// Where the time of a load went, seen from the thread that sends.
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct Times {
    pub bytes: u64,
    pub threads: usize,
    pub all: Duration,
    /// Waiting for a piece that was not made yet.
    pub waited: Duration,
}

/// Where the pieces of a load go.
trait Sink {
    /// Sends the first bytes of `buffer` as `piece`. They can still be on their way afterwards.
    fn send(&mut self, piece: Piece, buffer: Buffer) -> Result<()>;
    /// The buffer of the oldest piece not given back yet, once it has arrived. Without `wait` only
    /// if it has by now. None as well when no piece is under way.
    fn back(&mut self, wait: bool) -> Result<Option<Buffer>>;
}

/// Runs `produce` on its own thread and hands every piece it names to `send`, on this one.
#[cfg(test)]
pub(crate) fn run<R: Send>(
    threads: usize,
    produce: impl FnOnce(&Link) -> Result<R> + Send,
    send: impl FnMut(&Piece, &[u8]) -> Result<()>,
) -> Result<(R, Times)> {
    run_with_chunk(threads, UPLOAD_CHUNK, produce, send)
}

/// Like [`run`] with an explicit buffer length `chunk` (e.g. `2 << 20` matching pinned buffers)
/// and bounded buffer count (`threads + SPARE`) so tests exercise multi-piece offsets and
/// backpressure identically to real pinned card uploads.
#[cfg(test)]
pub(crate) fn run_with_chunk<R: Send>(
    threads: usize,
    chunk: usize,
    produce: impl FnOnce(&Link) -> Result<R> + Send,
    send: impl FnMut(&Piece, &[u8]) -> Result<()>,
) -> Result<(R, Times)> {
    struct Each<F>(F, Option<Buffer>);
    impl<F: FnMut(&Piece, &[u8]) -> Result<()>> Sink for Each<F> {
        fn send(&mut self, piece: Piece, buffer: Buffer) -> Result<()> {
            (self.0)(&piece, &buffer.bytes()[..piece.part.bytes() as usize])?;
            self.1 = Some(buffer);
            Ok(())
        }
        fn back(&mut self, _: bool) -> Result<Option<Buffer>> {
            Ok(self.1.take())
        }
    }
    let bufs = (0..threads + SPARE)
        .map(|_| Buffer::Heap(vec![0u8; chunk]))
        .collect();
    run_with(threads, bufs, produce, &mut Each(send, None))
}

/// Buffers for `threads` threads that the session copies from.
fn heap(threads: usize) -> Vec<Buffer> {
    // (their pages exist once a piece is written)
    (0..threads + SPARE).map(|_| Buffer::Heap(vec![0u8; UPLOAD_CHUNK])).collect()
}

/// Runs `produce` on its own thread and sends every piece it names to `sink`, on this one. The
/// pieces are made in `buffers`, all of one length.
// TODO(rusty-bends-overhaul): every buffer is free, held by one named piece or under way, and this
// thread waits for a name only while none is under way, so it and the producer never wait for each
// other.
#[cfg(not(all(target_os = "linux", target_arch = "x86_64")))]
fn run_with<R: Send>(
    threads: usize,
    buffers: Vec<Buffer>,
    produce: impl FnOnce(&Link) -> Result<R> + Send,
    sink: &mut impl Sink,
) -> Result<(R, Times)> {
    let start = Instant::now();
    let mut times = Times { threads, ..Default::default() };
    let chunk = buffers.first().ok_or("a load without buffers")?.bytes().len();
    thread::scope(|s| {
        let (pieces, named) = channel::<Piece>();
        let (back, free) = channel();
        for buffer in buffers {
            back.send(buffer)?;
        }
        let link = Link { pieces, free, chunk, threads };
        let producer = s.spawn(move || produce(&link).map_err(|e| e.to_string()));
        let sent = (|| -> Result<()> {
            loop {
                let piece = match named.try_recv() {
                    Ok(piece) => piece,
                    Err(e) => match sink.back(true)? {
                        // (the producer can be waiting for it, and is done when nobody takes it)
                        Some(buffer) => {
                            let _ = back.send(buffer.again());
                            continue;
                        }
                        None if e == TryRecvError::Disconnected => return Ok(()),
                        None => {
                            let t = Instant::now();
                            let Ok(piece) = named.recv() else { return Ok(()) };
                            times.waited += t.elapsed();
                            piece
                        }
                    },
                };
                let t = Instant::now();
                let buffer = piece.data.recv().map_err(|_| "a thread that makes weights ended")??;
                times.waited += t.elapsed();
                check_stop()?;
                times.bytes += piece.part.bytes();
                sink.send(piece, buffer)?;
                while let Some(buffer) = sink.back(false)? {
                    let _ = back.send(buffer.again());
                }
            }
        })();
        // The producer stops waiting for buffers and pieces.
        drop((named, back));
        let made = producer.join().map_err(|_| "the thread that reads the weights panicked")?;
        times.all = start.elapsed();
        sent?;
        Ok((made?, times))
    })
}

#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
fn run_with<R: Send>(
    threads: usize,
    buffers: Vec<Buffer>,
    produce: impl FnOnce(&Link) -> Result<R> + Send,
    sink: &mut impl Sink,
) -> Result<(R, Times)> {
    let start = Instant::now();
    let mut times = Times { threads, ..Default::default() };
    let chunk = buffers.first().ok_or("a load without buffers")?.bytes().len();
    let mut slots: Vec<Option<Buffer>> = buffers.into_iter().map(Some).collect();
    let mut sent_idx: VecDeque<usize> = VecDeque::new();
    let (pieces, named) = channel::<Piece>();
    let (back, free) = channel::<WorkBuf>();
    for (idx, slot) in slots.iter_mut().enumerate() {
        let buf = slot.as_mut().expect("initial buffer slot");
        let ptr = buf.bytes_mut().as_mut_ptr();
        let len = buf.bytes().len();
        back.send(WorkBuf { idx, ptr, len, long: None })?;
    }
    let tracker = crate::panic_guard::ParkTracker::new();
    let link = Link { pieces, free, chunk, threads, tracker: Arc::clone(&tracker) };
    let (res_tx, res_rx) = channel::<std::result::Result<R, String>>();
    // Declared AFTER `slots` so on normal return OR unwind in `sink`, `channels` drop FIRST
    // (waking any blocked producer/workers), then `tracker.wait_all()` confirms every thread has
    // exited or parked BEFORE `slots` drops.
    // TODO(rusty-bends-overhaul): no `WorkBuf` pointer outlives `slots`, including on `sink` unwind.
    struct RunGuard {
        channels: Option<(Receiver<Piece>, Sender<WorkBuf>)>,
        tracker: Arc<crate::panic_guard::ParkTracker>,
        any_parked: bool,
    }
    impl Drop for RunGuard {
        fn drop(&mut self) {
            drop(self.channels.take());
            self.any_parked = self.tracker.wait_all();
        }
    }
    let mut run_guard = RunGuard {
        channels: Some((named, back)),
        tracker: Arc::clone(&tracker),
        any_parked: false,
    };
    // SAFETY: `run_guard` calls `tracker.wait_all()` before `slots` or borrowed state drop.
    let spawn_res = unsafe {
        tracker.spawn(move || {
            let outcome = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                produce(&link).map_err(|e| e.to_string())
            }));
            if let Ok(res) = outcome {
                let _ = res_tx.send(res);
            }
        })
    };
    if let Err(e) = spawn_res {
        return Err(format!("failed to start weight packing producer: {e}").into());
    }
    let sent = (|| -> Result<()> {
        let (named, back) = run_guard.channels.as_ref().expect("channels live");
        loop {
            let piece = match named.try_recv() {
                Ok(piece) => piece,
                Err(e) => match sink.back(true)? {
                    Some(buffer) => {
                        let idx = sent_idx.pop_front().ok_or("upload buffer index missing")?;
                        let mut again = buffer.again();
                        let ptr = again.bytes_mut().as_mut_ptr();
                        let len = again.bytes().len();
                        slots[idx] = Some(again);
                        let _ = back.send(WorkBuf { idx, ptr, len, long: None });
                        continue;
                    }
                    None if e == TryRecvError::Disconnected => return Ok(()),
                    None => {
                        let t = Instant::now();
                        let piece = match recv_or_stop(named) {
                            Ok(piece) => piece,
                            Err(RecvStop::Disconnected) => return Ok(()),
                            Err(RecvStop::Stopped(e)) => return Err(e.into()),
                        };
                        times.waited += t.elapsed();
                        piece
                    }
                },
            };
            let t = Instant::now();
            let wbuf = match recv_or_stop(&piece.data) {
                Ok(filled) => filled?,
                Err(RecvStop::Stopped(e)) => return Err(e.into()),
                Err(RecvStop::Disconnected) => return Err("a thread that makes weights ended".into()),
            };
            times.waited += t.elapsed();
            check_stop()?;
            times.bytes += piece.part.bytes();
            let mut buffer = slots[wbuf.idx].take().ok_or("upload buffer slot missing")?;
            if let Some(long) = wbuf.long {
                buffer = Buffer::Long(long, Box::new(buffer));
            }
            sent_idx.push_back(wbuf.idx);
            sink.send(piece, buffer)?;
            while let Some(buffer) = sink.back(false)? {
                let idx = sent_idx.pop_front().ok_or("upload buffer index missing")?;
                let mut again = buffer.again();
                let ptr = again.bytes_mut().as_mut_ptr();
                let len = again.bytes().len();
                slots[idx] = Some(again);
                let _ = back.send(WorkBuf { idx, ptr, len, long: None });
            }
        }
    })();
    // Stop waiting for buffers/pieces, then wait until every spawned thread has exited or parked
    // before dropping `slots` (reclaiming all non-in-flight `UploadBuffer`s for `DagSession`).
    drop(run_guard.channels.take());
    let any_parked = tracker.wait_all();
    drop(run_guard);
    drop(slots);
    times.all = start.elapsed();
    sent?;
    if any_parked {
        return Err(check_stop()
            .err()
            .unwrap_or_else(|| "a thread that makes weights panicked".into())
            .into());
    }
    let made = res_rx
        .try_recv()
        .map_err(|_| "the thread that reads the weights panicked")?;
    Ok((made?, times))
}

/// The card a load fills.
pub(crate) struct Card<'s> {
    pub session: &'s mut DagSession,
    /// The buffers that hold every weight.
    pub buffers: &'s [ResidentBuffer],
    /// The card's grant, checked before every transfer.
    pub lease: Option<&'s Lease>,
    pub live: &'s LiveReporter,
}

/// Pinned buffers for `threads` threads out of `free` bytes: one each to fill and one each that is
/// full or under way. A quarter of the memory stays free. 0 when that is too few to be of use.
fn pinned(threads: usize, free: u64) -> usize {
    let room = (free / 4 * 3 / PINNED as u64) as usize;
    Some((2 * threads + SPARE).min(room)).filter(|&n| n > SPARE).unwrap_or(0)
}

/// The buffers of a load and how many of them are pinned: as many as [`pinned`] says, made by
/// `pin`, or ordinary ones where there are none to be had. They only cost the load some speed.
// TODO(rusty-bends-overhaul): a load always has buffers, all of one kind and one length.
fn buffers(threads: usize, free: u64, pin: impl FnOnce(usize) -> Result<Vec<Buffer>>) -> (Vec<Buffer>, usize) {
    match pinned(threads, free) {
        0 => (heap(threads), 0),
        n => pin(n).map(|all| (all, n)).unwrap_or_else(|e| {
            eprintln!("[gaudium] weights: no pinned buffers, the load copies its weights to the transfer buffer: {e}");
            (heap(threads), 0)
        }),
    }
}

/// `done`, after `drain` where it failed: the card is done with the buffers before a failed load
/// goes on to close it. A drain that fails is written behind the first reason, which then no longer
/// ends the text, so a stop with a failed drain is not taken for a clean one
/// (`direct_owner::end_of_failed_load`).
// TODO(rusty-bends-overhaul): the error of a failed load ends with its own reason iff its uploads
// drained without a complaint.
fn drained<R>(done: Result<R>, drain: impl FnOnce() -> Result<()>) -> Result<R> {
    done.map_err(|first| match drain() {
        Ok(()) => first,
        Err(e) => format!("{first} (its uploads did not drain: {e})").into(),
    })
}

/// Pieces on their way to a card.
struct Transfers<'s> {
    card: Card<'s>,
    progress: WeightUpload<'s>,
    /// In the order they were sent. The session has the buffers that are missing.
    sent: VecDeque<(Piece, ResidentBuffer, Option<Buffer>)>,
    /// Buffers the session gave back, of the oldest pieces that miss one.
    arrived: VecDeque<UploadBuffer>,
}

impl Sink for Transfers<'_> {
    fn send(&mut self, piece: Piece, buffer: Buffer) -> Result<()> {
        let Card { session, buffers, lease, .. } = &mut self.card;
        let (name, part) = (&piece.name, piece.part);
        let dst = *buffers.iter().find(|b| b.span().contains(part)).ok_or_else(|| format!("{name} lies outside the model's memory"))?;
        let at = part.address() - dst.address();
        if let Some(lease) = lease {
            lease.before_program()?;
        }
        let failed = |e: &dyn std::fmt::Display| format!("upload {name} at byte {at}: {e}");
        let held = match buffer {
            Buffer::Pinned(b) => {
                session.upload_from(dst, at, b, part.bytes()).map_err(|e| failed(&e))?;
                None
            }
            other => {
                session.upload_range(dst, at, &other.bytes()[..part.bytes() as usize]).map_err(|e| failed(&e))?;
                Some(other)
            }
        };
        self.sent.push_back((piece, dst, held));
        Ok(())
    }

    // TODO(rusty-bends-overhaul): a buffer is given back after its transfer, and with the piece it
    // was sent for: both queues are in the order of the uploads.
    fn back(&mut self, wait: bool) -> Result<Option<Buffer>> {
        let session = &mut *self.card.session;
        let Some((_, _, held)) = self.sent.front_mut() else { return Ok(None) };
        let buffer = match held.take() {
            Some(buffer) => buffer,
            None => {
                if self.arrived.is_empty() {
                    self.arrived.extend(session.uploaded()?);
                }
                let buffer = match self.arrived.pop_front() {
                    None if wait => session.wait_uploaded()?.ok_or("an upload buffer is missing")?,
                    None => return Ok(None),
                    Some(buffer) => buffer,
                };
                Buffer::Pinned(buffer)
            }
        };
        let (piece, dst, _) = self.sent.pop_front().ok_or("an upload without a piece")?;
        self.progress.completed(piece.part.bytes() as usize);
        for line in ends(piece.whole, piece.part) {
            let at = piece.part.address() - dst.address() + line.start as u64;
            if session.download_range(dst, at, line.len() as u64)? != buffer.bytes()[line] {
                return Err(format!("{} reads back wrong at byte {at}", piece.name).into());
            }
        }
        Ok(Some(buffer))
    }
}

impl Card<'_> {
    /// Uploads the weights `produce` names. The first and the last line of each are read back.
    pub(crate) fn load<R: Send>(self, produce: impl FnOnce(&Link) -> Result<R> + Send) -> Result<R> {
        let threads = threads()?;
        self.load_with_threads(threads, produce).map(|(made, _)| made)
    }

    /// Uploads the weights `produce` names using an explicit `threads` packing worker count,
    /// returning the producer's result and transfer timing breakdown.
    pub(crate) fn load_with_threads<R: Send>(
        self,
        threads: usize,
        produce: impl FnOnce(&Link) -> Result<R> + Send,
    ) -> Result<(R, Times)> {
        if let Some(lease) = self.lease {
            lease.verify()?;
        }
        let threads = threads.max(1);
        let free = self.session.upload_space()?;
        let (buffers, count) = buffers(threads, free, |n| Ok(self.session.upload_buffers(n, PINNED as u64)?.into_iter().map(Buffer::Pinned).collect()));
        // (a session that is no longer usable ends the load here)
        self.session.upload_space()?;
        let progress = self.live.weight_upload();
        let mut to = Transfers { card: self, progress, sent: VecDeque::new(), arrived: VecDeque::new() };
        let done = run_with(threads, buffers, produce, &mut to);
        let (made, t) = drained(done, || to.card.session.finish_uploads().map(drop))?;
        let from = if count == 0 { "copied to the transfer buffer".into() } else { format!("{count} pinned buffers") };
        eprintln!(
            "[gaudium] weights: {:.2} GiB on the card in {:.1} s ({:.1} s of it waiting for {} packing threads; {from})",
            t.bytes as f64 / (1u64 << 30) as f64,
            t.all.as_secs_f64(),
            t.waited.as_secs_f64(),
            t.threads
        );
        Ok((made, t))
    }
}

/// The bytes of `part` in the first and in the last line of `whole`.
fn ends(whole: Span, part: Span) -> impl Iterator<Item = std::ops::Range<usize>> {
    let (len, line) = (part.bytes() as usize, part.bytes().min(CACHE_LINE) as usize);
    let first = (part.address() == whole.address()).then_some(0..line);
    let last = part.address() + part.bytes() == whole.address() + whole.bytes();
    first.into_iter().chain((last && whole.bytes() > CACHE_LINE).then_some(len - line..len))
}

#[cfg(test)]
mod tests {
    use super::*;
    use g2cf_exec::arena::Arena;
    use std::sync::atomic::{AtomicUsize, Ordering};

    fn place(bytes: u64) -> Span {
        Arena::hbm(0x1001_6000_0000_0000, bytes.next_multiple_of(4096)).unwrap().backing().subspan(0, bytes).unwrap()
    }

    /// Whatever the number of threads, the card gets every weight once, in the order in which it
    /// was named, and the pieces under way never hold more than their buffers.
    #[test]
    fn weights_arrive_whole_and_in_order() {
        let long = 3 * UPLOAD_CHUNK + 700;
        let raw: Vec<u8> = (0..long).map(|i| ((i * 31) ^ (i / 239)) as u8).collect();
        for threads in [1, 3, 8] {
            let all = place(4 * long as u64);
            let at = |i: usize| all.subspan((i * long) as u64, long as u64).unwrap();
            let open = AtomicUsize::new(0);
            let (raw, open) = (&raw, &open);
            let mut got = vec![0u8; 4 * long];
            let mut end = 0;
            let (made, times) = run(
                threads,
                |link| {
                    let own = raw.clone();
                    link.pool(|pool| {
                        pool.copy("a", at(0), &own[..])?;
                        pool.copy_now("b", at(1), &raw.clone())?;
                        pool.pack("c", at(2), 1000, move |from, out| {
                            assert!(from.is_multiple_of(1000));
                            open.fetch_add(1, Ordering::Relaxed);
                            out.iter_mut().zip(&raw[from..]).for_each(|(o, r)| *o = !r);
                            Ok(())
                        })?;
                        pool.zeros("d", at(3))?;
                        assert!(pool.copy("e", at(3), &raw[1..]).is_err());
                        Ok(7)
                    })
                },
                |piece, bytes| {
                    let from = (piece.part.address() - all.address()) as usize;
                    assert_eq!((from, bytes.len() as u64), (end, piece.part.bytes()));
                    assert_eq!(&*piece.name, ["a", "b", "c", "d"][from / long]);
                    assert!(open.load(Ordering::Relaxed) * UPLOAD_CHUNK <= end + (threads + SPARE) * UPLOAD_CHUNK);
                    got[from..from + bytes.len()].copy_from_slice(bytes);
                    end += bytes.len();
                    Ok(())
                },
            )
            .unwrap();
            assert_eq!((made, times.bytes, end), (7, 4 * long as u64, 4 * long));
            assert!(got[..long] == raw[..] && got[long..2 * long] == raw[..]);
            assert!(got[2 * long..3 * long].iter().zip(raw).all(|(g, r)| *g == !r));
            assert!(got[3 * long..].iter().all(|&b| b == 0));
        }
    }

    /// A card that gives buffers back late never stops a load, however few there are, and a piece
    /// longer than a buffer arrives as one.
    #[test]
    fn a_load_goes_on_while_its_buffers_are_under_way() {
        #[derive(Default)]
        struct Late {
            out: VecDeque<(usize, Buffer)>,
            got: Vec<u8>,
        }
        impl Sink for Late {
            fn send(&mut self, piece: Piece, buffer: Buffer) -> Result<()> {
                self.out.push_back((piece.part.bytes() as usize, buffer));
                Ok(())
            }
            fn back(&mut self, wait: bool) -> Result<Option<Buffer>> {
                if !wait && self.out.len() < 3 {
                    return Ok(None);
                }
                Ok(self.out.pop_front().map(|(n, buffer)| {
                    self.got.extend(&buffer.bytes()[..n]);
                    assert_eq!(matches!(buffer, Buffer::Long(..)), n > 1000);
                    buffer
                }))
            }
        }
        let raw: Vec<u8> = (0..30_000).map(|i| ((i * 31) ^ (i / 239)) as u8).collect();
        let all = place(30_000);
        for (threads, buffers) in [(1, 1), (4, 2), (3, 9)] {
            let mut card = Late::default();
            let buffers = (0..buffers).map(|_| Buffer::Heap(vec![9; 1000])).collect();
            let (_, times) = run_with(
                threads,
                buffers,
                |link| {
                    link.pool(|pool| {
                        pool.copy("a", all.subspan(0, 10_500)?, &raw[..10_500])?;
                        let raw = &raw;
                        pool.pack("b", all.subspan(10_500, 9_500)?, 1_500, move |at, out| {
                            out.copy_from_slice(&raw[10_500 + at..][..out.len()]);
                            Ok(())
                        })?;
                        pool.copy_now("c", all.subspan(20_000, 10_000)?, &raw[20_000..])
                    })
                },
                &mut card,
            )
            .unwrap();
            assert!(card.got == raw && card.out.is_empty() && times.bytes == 30_000);
        }
    }

    #[test]
    fn pinned_buffers_leave_a_quarter_of_the_memory_free() {
        assert_eq!(pinned(17, 118 << 20), 38);
        assert_eq!(pinned(32, 118 << 20), 44);
        assert_eq!(pinned(1, 118 << 20), 6);
        assert_eq!([pinned(17, 12 << 20), pinned(17, 0)], [0, 0]);
    }

    /// The memory weights are sent through is asked for beside them, also where there are few or none.
    #[test]
    fn a_load_counts_its_buffers_beside_its_weights() {
        for threads in [1, 17, 32, 256] {
            let ordinary: u64 = heap(threads).iter().map(|b| b.bytes().len() as u64).sum();
            let blocks = (threads as u64 + 1) * (UPLOAD_CHUNK + BLOCK) as u64;
            assert_eq!(sending(threads), ordinary + blocks);
            assert!((pinned(threads, u64::MAX) * PINNED) as u64 <= ordinary);
            assert_eq!([in_memory([], threads), in_memory([[5, 3], [7, 0]], threads)], [ordinary + blocks, 15 + ordinary + blocks]);
            // of many weights two whole ones and the pieces under way
            let many = in_memory([[1 << 40, 1]; 9], threads);
            assert_eq!(many, (2 << 40) + 1 + 2 * ordinary + blocks);
        }
        assert_eq!(under_way(256), 4160 << 20);
    }

    #[test]
    fn a_load_without_pinned_memory_takes_ordinary_buffers() {
        let count = |free, pin: fn(usize) -> Result<Vec<Buffer>>| {
            let (all, pinned) = buffers(17, free, pin);
            assert!(all.iter().all(|b| b.bytes().len() == all[0].bytes().len()));
            (all.len(), all[0].bytes().len(), pinned)
        };
        let made = |n| Ok((0..n).map(|_| Buffer::Heap(vec![0; PINNED])).collect());
        let ordinary = (17 + SPARE, UPLOAD_CHUNK, 0);
        assert_eq!(count(118 << 20, made), (38, PINNED, 38));
        assert_eq!(count(118 << 20, |_| Err("the pool is in pieces".into())), ordinary);
        assert_eq!(count(0, |_| panic!("there is no room")), ordinary);
    }

    /// A stop whose uploads did not drain keeps both reasons and is no clean end of a load.
    #[test]
    fn a_failed_drain_is_told_with_the_reason_of_the_load() {
        use crate::engine::direct_load::STOPPED;
        let end = |drain: fn() -> Result<()>| drained::<()>(Err(STOPPED.into()), drain).unwrap_err().to_string();
        assert_eq!(end(|| Ok(())), STOPPED);
        let e = end(|| Err("late completion".into()));
        assert!(e.starts_with(STOPPED) && e.contains("late completion"), "{e}");
        crate::engine::direct_owner::assert_stop_counts(STOPPED.into(), true);
        crate::engine::direct_owner::assert_stop_counts(e, false);
        assert_eq!(drained(Ok(7), || panic!("nothing is under way")).unwrap(), 7);
    }

    /// A failure on any of the three sides ends the load with its own reason.
    #[test]
    fn a_failure_ends_the_load_with_its_reason() {
        let dst = place(40 * UPLOAD_CHUNK as u64);
        let load = |bad: usize, refuse: usize, stop: bool| {
            let mut sent = 0;
            let out = run(
                2,
                |link| {
                    link.pool(|pool| {
                        pool.pack("w", dst, UPLOAD_CHUNK, move |at, _| match at / UPLOAD_CHUNK {
                            i if i == bad => Err("bad matrix".into()),
                            i if i == bad + 1 && !stop => panic!("a panic"),
                            _ => Ok(()),
                        })?;
                        if stop { Err("no such tensor".into()) } else { Ok(()) }
                    })
                },
                |_, _| {
                    sent += 1;
                    if sent == refuse { Err("card says no".into()) } else { Ok(()) }
                },
            );
            (out.unwrap_err().to_string(), sent)
        };
        assert_eq!(load(5, 99, false), ("w: bad matrix".into(), 5));
        assert_eq!(load(99, 3, false), ("card says no".into(), 3));
        assert_eq!(load(99, 99, true), ("no such tensor".into(), 40));
    }

    #[test]
    fn the_first_and_the_last_line_of_a_weight_are_checked() {
        let all = place(1 << 20);
        let of = |whole: u64, at: u64, len: u64| ends(all.subspan(0, whole).unwrap(), all.subspan(at, len).unwrap()).collect::<Vec<_>>();
        assert_eq!(of(4096, 0, 4096), [0..128, 3968..4096]);
        assert_eq!(of(4096, 0, 1024), [0..128]);
        assert_eq!(of(4096, 1024, 1024), []);
        assert_eq!(of(4096, 4000, 96), [0..96]);
        assert_eq!(of(4, 0, 4), [0..4]);
    }

    #[test]
    fn a_number_of_threads_is_taken_from_the_front_only() {
        let v = |a: &[&str]| a.iter().map(|s| s.to_string()).collect::<Vec<_>>();
        let mut after_mode = v(&["gaudium", "--generate", FLAG, "3"]);
        assert_eq!(take_flag(&mut after_mode), Ok(None));
        assert_eq!(after_mode, ["gaudium", "--generate", FLAG, "3"]);
        for bad in [
            &["gaudium", FLAG][..],
            &["gaudium", FLAG, "0"],
            &["gaudium", FLAG, "257"],
            &["gaudium", FLAG, "-1"],
            &["gaudium", FLAG, "many"],
            &["gaudium", FLAG, "--help"],
        ] {
            let mut args = v(bad);
            assert!(take_flag(&mut args).is_err(), "{bad:?}");
            assert_eq!(args, bad, "failed take_flag must leave args untouched");
        }
        let mut front = v(&["gaudium", FLAG, "4", "--help"]);
        let env_before = std::env::var_os(ENV);
        assert_eq!(take_flag(&mut front), Ok(Some(4)));
        assert_eq!(front, ["gaudium", "--help"]);
        assert_eq!(configured(), None, "take_flag must not configure process state");
        assert_eq!(std::env::var_os(ENV), env_before, "take_flag must not mutate process env");
        for (raw, want) in [("1", 1), (" 12 ", 12), ("32", 32), ("256", 256)] {
            assert_eq!(parse(FLAG, raw), Ok(want));
            let mut args = v(&["gaudium", FLAG, raw, "--generate"]);
            assert_eq!(take_flag(&mut args), Ok(Some(want)));
            assert_eq!(args, ["gaudium", "--generate"]);
        }
        assert!(configure(0).is_err() && configure(257).is_err());
        assert_eq!(configured(), None);
        assert!((1..=MAX_THREADS).contains(&threads().unwrap()));
    }

    #[test]
    fn override_precedence_and_loader_budgets() {
        use std::ffi::OsString;
        let os = |s: &str| Some(OsString::from(s));
        // Explicit CLI override wins over unset, ordinary and invalid environment values.
        for env_var in [None, os("12"), os("oops"), os("0"), os("257")] {
            assert_eq!(threads_with(Some(6), env_var.clone(), || 160), Ok(6));
            assert_eq!(fair_threads_for_stages_with(Some(6), env_var.clone(), 4, || (160, 160)), Ok(6));
            assert_eq!(inherited_env_with(Some(6), env_var), os("6"));
        }
        // Without a CLI override, ordinary environment values apply to single and multi-card loaders.
        for (raw, want) in [("1", 1), (" 12 ", 12), ("32", 32), ("256", 256)] {
            assert_eq!(threads_with(None, os(raw), || 160), Ok(want));
            assert_eq!(fair_threads_for_stages_with(None, os(raw), 4, || (160, 160)), Ok(want));
            assert_eq!(inherited_env_with(None, os(raw)), os(raw));
        }
        for bad in ["", "0", "257", "-2", "oops"] {
            assert!(threads_with(None, os(bad), || 160).is_err(), "{bad}");
            assert!(fair_threads_for_stages_with(None, os(bad), 4, || (160, 160)).is_err(), "{bad}");
        }
        // Without either setting, default single-card threads stay within 1..=32 and fair-share stays bounded.
        assert_eq!(threads_with(None, None, || 160), Ok(MAX_THREADS));
        assert_eq!(threads_with(None, None, || 9), Ok(8));
        assert_eq!(threads_with(None, None, || 1), Ok(1));
        assert_eq!(fair_threads_for_stages_with(None, None, 4, || (160, 160)), Ok(12));
        assert_eq!(fair_threads_for_stages_with(None, None, 4, || (24, 24)), Ok(3));
        assert_eq!(fair_threads_for_stages_with(None, None, 4, || (12, 160)), Ok(9));
        assert_eq!(inherited_env_with(None, None), None);
    }

    #[test]
    fn configured_threads_reach_workers_and_children_without_mutating_env() {
        use std::ffi::{OsStr, OsString};
        use std::path::{Path, PathBuf};
        use std::process::Command;
        const CASE_VAR: &str = "PACKING_LOAD_THREADS_ISOLATED_CASE";
        const TEST_NAME: &str = "engine::direct_load::packing::tests::configured_threads_reach_workers_and_children_without_mutating_env";

        let env_of = |cmd: &Command| -> Option<OsString> {
            cmd.get_envs()
                .find(|(k, _)| *k == OsStr::new(ENV))
                .and_then(|(_, v)| v.map(OsStr::to_os_string))
        };
        let worker_spec = || crate::engine::multi_card::worker::WorkerOpenSpec {
            rank: 0,
            world_size: 2,
            pci: crate::engine::multi_card::pci::PciAddr::parse("01:00.0").unwrap(),
            accel_index: 0,
            module_id: Some(0),
            block_start: 0,
            block_end: 23,
            has_embedding: true,
            has_vision: false,
            has_final_head: false,
            has_drafter: false,
            max_ctx: 8192,
            lanes: 2,
            max_step_rows: 4,
            tile_rows: 16,
            border_token_bytes: 4096,
            planned_hbm_bytes: 64 << 30,
            transport_kind: crate::engine::multi_card::transport::TransportKind::HostMemory,
            allow_network_firmware: false,
            ring_slots: 2,
            max_slot_bytes: 1 << 20,
            kv_format_tag: 0,
            indexer_format_tag: 0,
            vision_max_patches: 0,
            model_dir: PathBuf::from("/model"),
            kernels_dir: PathBuf::from("/kernels"),
        };
        let check_all_launchers = |want: Option<&str>, want_direct_worker: Option<&str>| {
            let want_os = want.map(OsString::from);
            let want_dw = want_direct_worker.map(OsString::from);
            assert_eq!(env_of(&crate::engine::direct_worker::command(None).unwrap()), want_dw);
            assert_eq!(env_of(&crate::engine::direct_worker::command(Some(Path::new("/mock-profile"))).unwrap()), want_dw);

            let mut owner_open = Command::new("worker");
            crate::engine::direct_owner::configure(&mut owner_open, None).unwrap();
            assert_eq!(env_of(&owner_open), want_os);

            let mut owner_queued = Command::new("worker");
            crate::engine::direct_owner::configure(&mut owner_queued, Some(("alias", Path::new("/queue")))).unwrap();
            assert_eq!(env_of(&owner_queued), want_os);

            let cfg = crate::engine::EngineConfig::new(PathBuf::from("/model"), PathBuf::from("/kernels"));
            assert_eq!(env_of(&crate::engine::multi_card::seat::program(&cfg).unwrap()), want_os);
            let card_pci = crate::engine::multi_card::pci::PciAddr::parse("01:00.0").unwrap().canonical();
            let multicard = crate::engine::multi_card::seat::launcher_command(
                "run --only {pci}",
                &card_pci,
                Some(0),
                Path::new("/bin/gaudium"),
            )
            .unwrap();
            assert_eq!(env_of(&multicard), want_os);

            let mut stage_worker = Command::new("worker");
            crate::engine::multi_card::worker::configure_worker_command_with_flag(
                &mut stage_worker,
                "--nc-card-worker",
                &worker_spec(),
                "tag",
                None,
                None,
            );
            assert_eq!(env_of(&stage_worker), want_os);

            let calib = crate::engine::first_scales::calibration_command(
                Command::new("/bin/gaudium"),
                &cfg,
                "--q3-direct",
                Path::new("/h6"),
                Path::new("/out/act.txt"),
            );
            assert_eq!(env_of(&calib), want_os);

            let suite_row = crate::vision::suite::row_process(
                Path::new("/bin/gaudium"),
                &["--generate".to_string()],
            );
            assert_eq!(env_of(&suite_row), want_os);
        };

        if let Ok(case) = std::env::var(CASE_VAR) {
            match case.as_str() {
                "configured_unset_env" => {
                    assert_eq!(std::env::var_os(ENV), None);
                    assert_eq!(configured(), None);
                    check_all_launchers(None, None);
                    configure(5).unwrap();
                    assert_eq!(std::env::var_os(ENV), None, "configure must not mutate process env");
                    assert_eq!(configured(), Some(5));
                    assert_eq!(threads(), Ok(5));
                    assert_eq!(load_threads(), 5);
                    assert_eq!(fair_threads_for_stages(4), Ok(5));
                    assert_eq!(child_env(), Some((ENV, "5".into())));
                    assert_eq!(inherited_env(), Some(OsString::from("5")));
                    configure(9).unwrap();
                    assert_eq!(configured(), Some(5), "OnceLock keeps the first configured value");
                    check_all_launchers(Some("5"), Some("5"));
                }
                "configured_beats_env" => {
                    assert_eq!(std::env::var_os(ENV), Some(OsString::from("19")));
                    assert_eq!(threads(), Ok(19));
                    assert_eq!(load_threads(), 19);
                    assert_eq!(fair_threads_for_stages(4), Ok(19));
                    check_all_launchers(None, Some("19"));

                    configure(7).unwrap();
                    assert_eq!(std::env::var_os(ENV), Some(OsString::from("19")), "parent env stays unchanged");
                    assert_eq!(threads(), Ok(7));
                    assert_eq!(load_threads(), 7);
                    assert_eq!(fair_threads_for_stages(4), Ok(7));
                    check_all_launchers(Some("7"), Some("7"));

                    // Spawn a real grandchild through direct_owner::configure to verify kernel env inheritance.
                    let mut grandchild = Command::new(std::env::current_exe().unwrap());
                    grandchild
                        .args(["--exact", TEST_NAME, "--nocapture"])
                        .env(CASE_VAR, "grandchild_observes_7");
                    crate::engine::direct_owner::configure(&mut grandchild, None).unwrap();
                    let out = grandchild.output().unwrap();
                    assert!(
                        out.status.success(),
                        "grandchild failed: {}{}",
                        String::from_utf8_lossy(&out.stdout),
                        String::from_utf8_lossy(&out.stderr),
                    );
                }
                "grandchild_observes_7" => {
                    assert_eq!(configured(), None);
                    assert_eq!(std::env::var_os(ENV), Some(OsString::from("7")));
                    assert_eq!(threads(), Ok(7));
                    assert_eq!(load_threads(), 7);
                    assert_eq!(fair_threads_for_stages(4), Ok(7));
                }
                "configured_beats_invalid_env" => {
                    assert_eq!(std::env::var_os(ENV), Some(OsString::from("oops")));
                    assert!(threads().is_err());
                    assert!(fair_threads_for_stages(4).is_err());
                    assert_eq!(load_threads(), MAX_THREADS);
                    configure(3).unwrap();
                    assert_eq!(std::env::var_os(ENV), Some(OsString::from("oops")));
                    assert_eq!(threads(), Ok(3));
                    assert_eq!(load_threads(), 3);
                    assert_eq!(fair_threads_for_stages(4), Ok(3));
                    check_all_launchers(Some("3"), Some("3"));
                }
                "env_import_only" => {
                    assert_eq!(configured(), None);
                    assert_eq!(std::env::var_os(ENV), Some(OsString::from("6")));
                    assert_eq!(threads(), Ok(6));
                    assert_eq!(load_threads(), 6);
                    assert_eq!(fair_threads_for_stages(4), Ok(6));
                    assert_eq!(child_env(), None);
                    assert_eq!(inherited_env(), Some(OsString::from("6")));
                    check_all_launchers(None, Some("6"));
                }
                "default_bounds" => {
                    assert_eq!(configured(), None);
                    assert_eq!(std::env::var_os(ENV), None);
                    assert!((1..=MAX_THREADS).contains(&threads().unwrap()));
                    assert!((1..=MAX_THREADS).contains(&load_threads()));
                    assert!((1..=12).contains(&fair_threads_for_stages(4).unwrap()));
                    check_all_launchers(None, None);
                }
                other => panic!("unknown isolated case: {other}"),
            }
            return;
        }

        let run_case = |case: &str, env_value: Option<&str>| {
            let mut cmd = Command::new(std::env::current_exe().unwrap());
            cmd.args(["--exact", TEST_NAME, "--nocapture"]).env_clear().env(CASE_VAR, case);
            if let Some(lib_path) = std::env::var_os("LD_LIBRARY_PATH") {
                cmd.env("LD_LIBRARY_PATH", lib_path);
            }
            if let Some(val) = env_value {
                cmd.env(ENV, val);
            }
            let out = cmd.output().unwrap();
            assert!(
                out.status.success(),
                "case {case} failed: {}{}",
                String::from_utf8_lossy(&out.stdout),
                String::from_utf8_lossy(&out.stderr),
            );
        };

        run_case("configured_unset_env", None);
        run_case("configured_beats_env", Some("19"));
        run_case("configured_beats_invalid_env", Some("oops"));
        run_case("env_import_only", Some("6"));
        run_case("default_bounds", None);
    }

    #[test]
    fn fair_thread_budget_shares_host_across_stages() {
        assert_eq!(fair_thread_budget(160, 4), 12); // 48 / 160 across 4 cards
        assert_eq!(fair_thread_budget(160, 1), 12);
        assert_eq!(fair_thread_budget(24, 1), 12);
        assert_eq!(fair_thread_budget(24, 4), 3); // 12 / 24 across 4 cards
        assert_eq!(fair_thread_budget(8, 4), 1);
        assert_eq!(fair_thread_budget(1, 4), 1);
        // Per-card cgroup/cpuset (20 of 160 host CPUs per worker): do not divide twice by 4.
        assert_eq!(fair_thread_budget_with_host(20, 160, 4), 12);
        assert_eq!(fair_thread_budget_with_host(12, 160, 4), 9);
    }

    #[test]
    fn pool_enforces_thread_cap_across_pieces_and_tasks() {
        use std::time::Duration;
        let chunk = 64 << 10;
        for threads in [1usize, 2, 10] {
            let active = Arc::new(AtomicUsize::new(0));
            let peak = Arc::new(AtomicUsize::new(0));
            let bump = |a: &AtomicUsize, p: &AtomicUsize| {
                let now = a.fetch_add(1, Ordering::AcqRel) + 1;
                p.fetch_max(now, Ordering::AcqRel);
                thread::sleep(Duration::from_millis(1));
                a.fetch_sub(1, Ordering::AcqRel);
            };
            let dst = place((8 * chunk) as u64);
            let a_ref = Arc::clone(&active);
            let p_ref = Arc::clone(&peak);
            let mut got = vec![0u8; 8 * chunk];
            let (sum, times) = run_with_chunk(
                threads,
                chunk,
                move |link| {
                    link.pool(|pool| {
                        assert_eq!(pool.threads(), threads);
                        let a1 = Arc::clone(&a_ref);
                        let p1 = Arc::clone(&p_ref);
                        let mapped = pool.par_try_map((0..24usize).collect(), move |i| {
                            bump(&a1, &p1);
                            Ok(i * 2)
                        })?;
                        let a2 = Arc::clone(&a_ref);
                        let p2 = Arc::clone(&p_ref);
                        let tasks: Vec<Box<dyn FnOnce() -> std::result::Result<usize, String> + Send>> =
                            (0..16usize)
                                .map(|i| {
                                    let a = Arc::clone(&a2);
                                    let p = Arc::clone(&p2);
                                    Box::new(move || {
                                        bump(&a, &p);
                                        Ok(i)
                                    }) as _
                                })
                                .collect();
                        let bg = pool.submit_tasks(tasks)?;
                        let a3 = Arc::clone(&a_ref);
                        let p3 = Arc::clone(&p_ref);
                        pool.pack("p", dst, 256, move |at, out| {
                            bump(&a3, &p3);
                            out.fill((at / chunk) as u8);
                            Ok(())
                        })?;
                        let bg_vals = bg.join()?;
                        Ok(mapped.iter().sum::<usize>() + bg_vals.iter().sum::<usize>())
                    })
                },
                |piece, bytes| {
                    let off = (piece.part.address() - dst.address()) as usize;
                    got[off..off + bytes.len()].copy_from_slice(bytes);
                    Ok(())
                },
            )
            .unwrap();
            assert_eq!(sum, (0..24).map(|i| i * 2).sum::<usize>() + (0..16).sum::<usize>());
            assert_eq!(times.bytes, (8 * chunk) as u64);
            assert_eq!(active.load(Ordering::Acquire), 0);
            assert!(
                peak.load(Ordering::Acquire) <= threads,
                "threads={threads}: peak active workers {} exceeded cap",
                peak.load(Ordering::Acquire)
            );
            if threads == 1 {
                assert_eq!(peak.load(Ordering::Acquire), 1);
            }
        }
    }

    #[test]
    fn failed_sink_backpressure_and_drain_preserve_reason_and_release_closures() {
        struct DelayedFailSink {
            in_flight: VecDeque<Buffer>,
            fail_send_at: usize,
            sent: usize,
            max_in_flight: usize,
        }
        impl Sink for DelayedFailSink {
            fn send(&mut self, _: Piece, buffer: Buffer) -> Result<()> {
                self.sent += 1;
                if self.sent == self.fail_send_at {
                    return Err("upload refused".into());
                }
                self.in_flight.push_back(buffer);
                Ok(())
            }
            fn back(&mut self, wait: bool) -> Result<Option<Buffer>> {
                if wait || self.in_flight.len() >= self.max_in_flight {
                    return Ok(self.in_flight.pop_front());
                }
                Ok(None)
            }
        }

        let chunk = 64 << 10;
        let dst = place((32 * chunk) as u64);
        // Case 1: fill error under backpressure + drain failure appends secondary error.
        let retained = Arc::new(AtomicUsize::new(0));
        let mut sink = DelayedFailSink {
            in_flight: VecDeque::new(),
            fail_send_at: 999,
            sent: 0,
            max_in_flight: 3,
        };
        let bufs = (0..6).map(|_| Buffer::Heap(vec![0u8; chunk])).collect();
        let ret_c = Arc::clone(&retained);
        let done = run_with(
            2,
            bufs,
            move |link| {
                link.pool(|pool| {
                    struct Guard(Arc<AtomicUsize>);
                    impl Drop for Guard {
                        fn drop(&mut self) {
                            self.0.fetch_sub(1, Ordering::AcqRel);
                        }
                    }
                    ret_c.fetch_add(1, Ordering::AcqRel);
                    let g = Arc::new(Guard(Arc::clone(&ret_c)));
                    pool.pack("w", dst, 256, move |at, out| {
                        let _keep = &g;
                        if at == 4 * chunk {
                            return Err("fill failed".into());
                        }
                        out.fill(1);
                        Ok(())
                    })
                })
            },
            &mut sink,
        );
        let err = drained(done, || Err("dma hang".into())).unwrap_err().to_string();
        assert!(err.starts_with("w: fill failed"), "{err}");
        assert!(err.contains("its uploads did not drain: dma hang"), "{err}");
        assert_eq!(retained.load(Ordering::Acquire), 0);

        // Case 2: sink upload refusal with buffers outstanding releases all closures cleanly.
        let retained2 = Arc::new(AtomicUsize::new(0));
        let mut sink2 = DelayedFailSink {
            in_flight: VecDeque::new(),
            fail_send_at: 3,
            sent: 0,
            max_in_flight: 2,
        };
        let bufs2 = (0..6).map(|_| Buffer::Heap(vec![0u8; chunk])).collect();
        let ret2_c = Arc::clone(&retained2);
        let done2 = run_with(
            2,
            bufs2,
            move |link| {
                link.pool(|pool| {
                    struct Guard(Arc<AtomicUsize>);
                    impl Drop for Guard {
                        fn drop(&mut self) {
                            self.0.fetch_sub(1, Ordering::AcqRel);
                        }
                    }
                    ret2_c.fetch_add(1, Ordering::AcqRel);
                    let g = Arc::new(Guard(Arc::clone(&ret2_c)));
                    pool.pack("w", dst, 256, move |_, out| {
                        let _keep = &g;
                        out.fill(2);
                        Ok(())
                    })
                })
            },
            &mut sink2,
        );
        let err2 = drained(done2, || Ok(())).unwrap_err().to_string();
        assert_eq!(err2, "upload refused");
        assert_eq!(retained2.load(Ordering::Acquire), 0);
    }

    /// Runs `f` on a helper thread with a hard deadline so a deadlocked Condvar/scope wait fails
    /// deterministically instead of hanging the test runner.
    fn run_with_deadline<T: Send + 'static>(
        what: &str,
        deadline: Duration,
        f: impl FnOnce() -> T + Send + 'static,
    ) -> T {
        let (tx, rx) = channel();
        let h = thread::spawn(move || {
            let out = f();
            let _ = tx.send(out);
        });
        match rx.recv_timeout(deadline) {
            Ok(val) => {
                h.join().expect("deadline helper thread panicked");
                val
            }
            Err(_) => panic!("{what}: timed out after {deadline:?} (deadlocked worker shutdown)"),
        }
    }

    #[test]
    fn producer_panic_after_submitted_piece_and_task_terminates_and_drains() {
        let deadline = Duration::from_secs(5);
        // 1. Non-Nemo consumer pattern (`pool.copy` + `pool.pack`) that panics after naming pieces.
        let (err_msg, drain_ran, live_after) = run_with_deadline("non-nemo producer panic", deadline, || {
            let chunk = 64 << 10;
            let dst = place((6 * chunk) as u64);
            let raw = vec![0x5Au8; 2 * chunk];
            let retained = Arc::new(AtomicUsize::new(0));
            let ret_c = Arc::clone(&retained);
            let drained_flag = Arc::new(AtomicBool::new(false));
            let df = Arc::clone(&drained_flag);
            let done = run_with_chunk::<()>(
                3,
                chunk,
                move |link| {
                    link.pool(|pool| {
                        struct Guard(Arc<AtomicUsize>);
                        impl Drop for Guard {
                            fn drop(&mut self) {
                                self.0.fetch_sub(1, Ordering::AcqRel);
                            }
                        }
                        ret_c.fetch_add(1, Ordering::AcqRel);
                        let g = Arc::new(Guard(Arc::clone(&ret_c)));
                        // Standard non-Nemo calls: copy + pack, then panic mid-load.
                        pool.copy("emb", dst.subspan(0, (2 * chunk) as u64).unwrap(), raw)?;
                        pool.pack(
                            "proj",
                            dst.subspan((2 * chunk) as u64, (4 * chunk) as u64).unwrap(),
                            256,
                            move |_, out| {
                                let _keep = &g;
                                out.fill(0x33);
                                Ok(())
                            },
                        )?;
                        let bg_g = Arc::new(Guard({
                            ret_c.fetch_add(1, Ordering::AcqRel);
                            Arc::clone(&ret_c)
                        }));
                        let _bg = pool.submit_tasks(vec![Box::new(move || {
                            let _keep = &bg_g;
                            thread::sleep(Duration::from_millis(5));
                            Ok(())
                        })])?;
                        panic!("simulated producer panic after submitted pieces");
                    })
                },
                |_, _| Ok(()),
            );
            let out = drained(done, || {
                df.store(true, Ordering::Release);
                Ok(())
            });
            (
                out.unwrap_err().to_string(),
                drained_flag.load(Ordering::Acquire),
                retained.load(Ordering::Acquire),
            )
        });
        assert_eq!(err_msg, "the thread that reads the weights panicked");
        assert!(drain_ran, "owner never reached finish_uploads drain after producer panic");
        assert_eq!(live_after, 0, "queued closures/Arcs leaked after producer panic");
    }

    #[test]
    fn partial_worker_spawn_failure_wakes_started_workers_before_deadline() {
        let deadline = Duration::from_secs(5);
        for panic_on_spawn in [false, true] {
            let label = if panic_on_spawn {
                "partial worker spawn panic"
            } else {
                "partial worker spawn error"
            };
            let (err_msg, worker0_started, worker0_exited, drain_ran) =
                run_with_deadline(label, deadline, move || {
                    let chunk = 64 << 10;
                    let w0_started = Arc::new(AtomicBool::new(false));
                    let w0_exited = Arc::new(AtomicBool::new(false));
                    let s_flag = Arc::clone(&w0_started);
                    let e_flag = Arc::clone(&w0_exited);
                    let drain_flag = Arc::new(AtomicBool::new(false));
                    let d_flag = Arc::clone(&drain_flag);
                    let done = run_with_chunk::<()>(
                        3,
                        chunk,
                        move |link| {
                            let (ready_tx, ready_rx) = channel::<()>();
                            link.pool_with_spawner(
                                |idx, spawner, task| {
                                    if idx == 0 {
                                        let sf = Arc::clone(&s_flag);
                                        let ef = Arc::clone(&e_flag);
                                        let tx = ready_tx.clone();
                                        let run = move || {
                                            sf.store(true, Ordering::Release);
                                            let _ = tx.send(());
                                            task();
                                            ef.store(true, Ordering::Release);
                                        };
                                        #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
                                        {
                                            // SAFETY: `pool_with_spawner` waits on the tracker before
                                            // returning or unwinding.
                                            unsafe { spawner.spawn(run) }.map_err(|e| e.into())
                                        }
                                        #[cfg(not(all(target_os = "linux", target_arch = "x86_64")))]
                                        {
                                            thread::Builder::new()
                                                .spawn_scoped(spawner, run)
                                                .map(|_| ())
                                                .map_err(|e| e.into())
                                        }
                                    } else {
                                        // Ensure worker 0 is already running and parked on Condvar.
                                        ready_rx
                                            .recv_timeout(Duration::from_secs(2))
                                            .expect("worker 0 did not start");
                                        thread::sleep(Duration::from_millis(10));
                                        if panic_on_spawn {
                                            panic!("simulated thread spawn panic on worker {idx}");
                                        } else {
                                            Err(format!("EAGAIN spawning worker {idx}").into())
                                        }
                                    }
                                },
                                |_pool| Ok(()),
                            )
                        },
                        |_, _| Ok(()),
                    );
                    let out = drained(done, || {
                        d_flag.store(true, Ordering::Release);
                        Ok(())
                    });
                    (
                        out.unwrap_err().to_string(),
                        w0_started.load(Ordering::Acquire),
                        w0_exited.load(Ordering::Acquire),
                        drain_flag.load(Ordering::Acquire),
                    )
                });
            assert!(worker0_started, "{label}: worker 0 never started");
            assert!(worker0_exited, "{label}: worker 0 never woke and exited");
            assert!(drain_ran, "{label}: owner never reached finish_uploads drain");
            if panic_on_spawn {
                assert_eq!(err_msg, "the thread that reads the weights panicked");
            } else {
                assert_eq!(err_msg, "EAGAIN spawning worker 1");
            }
        }
    }

    /// `#1131` Part 1: in the plain Cargo build, a fault signal parking a packing worker thread
    /// ends `packing::run` promptly so the card owner drains and closes its mock card cleanly.
    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    #[test]
    fn parked_packing_worker_lets_owner_drain_mock_card_in_plain_cargo() {
        const CHILD: &str = "GAUDIUM_PACKING_PARK_CHILD";
        const DIR: &str = "GAUDIUM_PACKING_PARK_DIR";
        if let Ok(dir) = std::env::var(DIR) {
            if std::env::var_os(CHILD).is_some() {
                let dir = std::path::PathBuf::from(dir);
                crate::signals::install();
                crate::panic_guard::install().unwrap();
                crate::panic_guard::set_limit(Duration::from_secs(10));
                crate::panic_guard::only_the_guard_may_stop();
                let opened = crate::panic_guard::opening().unwrap();
                let card = std::fs::File::open(dir.join("accel/accel0")).unwrap();
                let span = place(64);
                let res = run(
                    2,
                    move |link| {
                        link.pool(|pool| {
                            pool.pack("w", span, 64, |_, _| {
                                gaudium_base::trial_panic(0);
                                Ok(())
                            })
                        })
                    },
                    |_, _| Ok(()),
                );
                assert!(res.is_err(), "packing::run must fail when a worker parks: {res:?}");
                drop(card);
                opened.closed(true);
                std::fs::write(dir.join("drained"), "ok").unwrap();
                std::process::exit(0);
            }
        }
        let dir = std::env::temp_dir().join(format!("gaudium-pack-park-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(dir.join("accel")).unwrap();
        std::fs::write(dir.join("accel/accel0"), "").unwrap();
        let name = concat!(module_path!(), "::parked_packing_worker_lets_owner_drain_mock_card_in_plain_cargo")
            .strip_prefix("gaudium::")
            .unwrap();
        let start = Instant::now();
        let out = std::process::Command::new(std::env::current_exe().unwrap())
            .args(["--exact", name, "--nocapture"])
            .env(CHILD, "1")
            .env(DIR, &dir)
            .output()
            .unwrap();
        let drained = dir.join("drained").exists();
        let _ = std::fs::remove_dir_all(&dir);
        assert_eq!(
            out.status.code(),
            Some(crate::panic_guard::EXIT_CODE),
            "drained={drained} took={:?}\nstderr={}",
            start.elapsed(),
            String::from_utf8_lossy(&out.stderr)
        );
        assert!(drained && start.elapsed() < Duration::from_secs(10));
    }
}
