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
use crate::engine::qwen4::direct::device::Lease;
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
        mpsc::{channel, Receiver, Sender, TryRecvError},
        Arc, Mutex,
    },
    thread,
    time::{Duration, Instant},
};

type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;
/// A buffer whose first bytes are a piece, or why it could not be made.
type Filled = std::result::Result<Buffer, String>;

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

/// The flag and the variable for the number of threads that make weights. The flag sets the
/// variable, which the workers of a server inherit.
pub const FLAG: &str = "--load-threads";
pub const ENV: &str = "GAUDIUM_LOAD_THREADS";
/// More threads than this wait for the one that sends.
const MAX_THREADS: usize = 32;
/// Pieces that are finished or on their way beside those the threads work on.
const SPARE: usize = 4;
/// Bytes of a pinned buffer. The card reads three at a time.
const PINNED: usize = 2 << 20;
/// What a file is read by past the page cache.
const BLOCK: usize = 4096;

/// Takes `--load-threads <n>` from the front of `args` into the environment.
pub fn take_flag(args: &mut Vec<String>) -> std::result::Result<bool, String> {
    if args.get(1).map(String::as_str) != Some(FLAG) {
        return Ok(false);
    }
    let n = parse(FLAG, args.get(2).ok_or_else(|| format!("{FLAG} needs a number of threads"))?)?;
    // SAFETY: called from `main` before it starts a thread.
    unsafe { std::env::set_var(ENV, n.to_string()) };
    args.drain(1..3);
    Ok(true)
}

fn parse(what: &str, value: &str) -> std::result::Result<usize, String> {
    let n = value.trim().parse().ok().filter(|n| (1..=256).contains(n));
    n.ok_or_else(|| format!("{what} expects 1 to 256 threads, got '{value}'"))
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
/// other jobs. Honors `GAUDIUM_LOAD_THREADS` when explicitly set; otherwise caps each loader at
/// a fair share of its allowed CPUs (at most 12 threads/card, e.g. 48/160 total across 4 cards).
/// When the process is already restricted by a cgroup/cpuset to a small fraction of the machine
/// (e.g. a per-card slice), avoids dividing that private slice a second time by `world_size`.
pub(crate) fn fair_threads_for_stages(world_size: usize) -> std::result::Result<usize, String> {
    match std::env::var(ENV) {
        Ok(v) => parse(ENV, &v),
        Err(_) => {
            let avail = thread::available_parallelism().map_or(8, |n| n.get());
            let host = host_cpu_count().unwrap_or(avail).max(avail);
            Ok(fair_thread_budget_with_host(avail, host, world_size))
        }
    }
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
    match std::env::var(ENV) {
        Ok(v) => parse(ENV, &v),
        Err(_) => Ok(thread::available_parallelism().map_or(4, |n| n.get()).saturating_sub(1).clamp(1, MAX_THREADS)),
    }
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
        read_file_parallel(&file, at + lead, blocks.get_mut(start..start + len)?, 1).then_some((lead as usize, start, len, blocks))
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

struct Job<'env> {
    fill: Fill<'env>,
    bytes: usize,
    buffer: Buffer,
    done: Sender<Filled>,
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
    free: Receiver<Buffer>,
    /// Bytes of a buffer.
    chunk: usize,
    threads: usize,
}

const GONE: &str = "the weight upload ended early";

impl Link {
    /// Runs `f` with the threads that make the weights it names. What the weights are made from
    /// has to outlive the call.
    pub(crate) fn pool<'env, R>(&self, f: impl FnOnce(&Pool<'_, 'env>) -> Result<R>) -> Result<R> {
        let (jobs, queue) = channel::<Job<'env>>();
        let queue = Mutex::new(queue);
        thread::scope(|s| {
            for _ in 0..self.threads {
                s.spawn(|| work(&queue));
            }
            // (the threads end when the pool, their only sender, is gone)
            let pool = Pool { link: self, jobs };
            f(&pool)
        })
    }
}

fn work(queue: &Mutex<Receiver<Job<'_>>>) {
    loop {
        let Ok(Ok(job)) = queue.lock().map(|q| q.recv()) else { return };
        let Job { fill, bytes, mut buffer, done } = job;
        let made = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| fill(&mut buffer.bytes_mut()[..bytes])));
        let made = made.unwrap_or_else(|_| Err("a thread that makes weights panicked".into()));
        // (nobody waits for it once the upload has ended)
        let _ = done.send(made.map(|()| buffer));
    }
}

/// Names the weights of a load, in the order in which the card gets them.
pub(crate) struct Pool<'p, 'env> {
    link: &'p Link,
    jobs: Sender<Job<'env>>,
}

impl<'env> Pool<'_, 'env> {
    fn piece(&self, name: &Arc<str>, whole: Span, at: u64, bytes: usize) -> Result<(Buffer, Sender<Filled>)> {
        check_stop()?;
        let mut buffer = self.link.free.recv().map_err(|_| GONE)?;
        if bytes > buffer.bytes().len() {
            buffer = Buffer::Long(vec![0; bytes], Box::new(buffer));
        }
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
            self.jobs.send(Job { fill, bytes, buffer, done }).map_err(|_| GONE)?;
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
    run_with(threads, heap(threads), produce, &mut Each(send, None))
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
        assert_eq!(take_flag(&mut v(&["gaudium", "--generate", FLAG, "3"])), Ok(false));
        for bad in [&["gaudium", FLAG][..], &["gaudium", FLAG, "0"], &["gaudium", FLAG, "many"]] {
            assert!(take_flag(&mut v(bad)).is_err(), "{bad:?}");
        }
        assert_eq!(parse(FLAG, "12"), Ok(12));
        assert!((1..=MAX_THREADS).contains(&threads().unwrap()));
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
}
