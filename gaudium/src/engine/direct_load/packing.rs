//! The weights of a Direct load on their way to the card.
//!
//! Three parts work at the same time. A producer thread walks the weights of a family and says how
//! the bytes of each are made. A pool of threads makes them, in pieces of at most [`UPLOAD_CHUNK`]
//! bytes, each in a buffer of its own. The thread that owns the session sends the pieces, in the
//! order in which the producer named them, so what the card receives does not depend on the number
//! of threads.
//!
//! The host memory is bounded: [`run`] makes a fixed number of buffers, a piece holds one from the
//! moment it is named until it is on the card, and the producer waits while there is none. None of
//! it is pinned: the session copies a piece to its own transfer buffer.
use super::{check_stop, UPLOAD_CHUNK};
use crate::engine::fp8_onescale::Codes;
use crate::engine::qwen4::direct::device::Lease;
use crate::live_report::LiveReporter;
use crate::safetensors::{advise_dontneed, advise_sequential};
use crate::synapse::upload::{cold_mapping, read_file_parallel};
use g2cf_exec::{
    arena::{Span, CACHE_LINE},
    runtime::dag::{DagSession, ResidentBuffer},
};
use std::{
    borrow::Cow,
    sync::{
        mpsc::{channel, Receiver, Sender},
        Arc, Mutex,
    },
    thread,
    time::{Duration, Instant},
};

type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;
/// A buffer whose first bytes are a piece, or why it could not be made.
type Filled = std::result::Result<Vec<u8>, String>;

/// The flag and the variable for the number of threads that make weights. The flag sets the
/// variable, which the workers of a server inherit.
pub const FLAG: &str = "--load-threads";
pub const ENV: &str = "GAUDIUM_LOAD_THREADS";
/// More threads than this wait for the one that sends.
const MAX_THREADS: usize = 32;
/// Pieces that are finished or on their way beside those the threads work on.
const SPARE: usize = 4;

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
    const BLOCK: usize = 4096;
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
    buffer: Vec<u8>,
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
    free: Receiver<Vec<u8>>,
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
        let made = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| fill(&mut buffer[..bytes])));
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
    fn piece(&self, name: &Arc<str>, whole: Span, at: u64, bytes: usize) -> Result<(Vec<u8>, Sender<Filled>)> {
        check_stop()?;
        let buffer = self.link.free.recv().map_err(|_| GONE)?;
        let (done, data) = channel();
        let part = whole.subspan(at, bytes as u64)?;
        self.link.pieces.send(Piece { name: name.clone(), whole, part, data }).map_err(|_| GONE)?;
        Ok((buffer, done))
    }

    /// The weight at `dst`, made by `fill(at, out)` in pieces `out` that start at byte `at` of it.
    /// Every piece but the last is a whole number of `step` bytes.
    // TODO(rusty-bends-overhaul): the pieces cover `dst` once, in order, each at a multiple of
    // `step` and within one buffer.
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
        let (size, total) = (UPLOAD_CHUNK / step * step, usize::try_from(dst.bytes())?);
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
        self.pack(name, dst, UPLOAD_CHUNK, move |at, out| {
            read(&src.bytes()[at..][..out.len()], out);
            Ok(())
        })
    }

    /// As [`Self::copy`] for bytes that do not outlive the call: this thread copies them.
    pub(crate) fn copy_now(&self, name: &str, dst: Span, src: &[u8]) -> Result<()> {
        fits(name, dst, src)?;
        let name = Arc::from(name);
        for (i, part) in src.chunks(UPLOAD_CHUNK).enumerate() {
            let (mut buffer, done) = self.piece(&name, dst, (i * UPLOAD_CHUNK) as u64, part.len())?;
            read(part, &mut buffer[..part.len()]);
            done.send(Ok(buffer)).map_err(|_| GONE)?;
        }
        Ok(())
    }

    /// Zeros at `dst`.
    pub(crate) fn zeros(&self, name: &str, dst: Span) -> Result<()> {
        self.pack(name, dst, UPLOAD_CHUNK, |_, out| {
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

/// Where the time of [`run`] went, seen from the thread that sends.
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct Times {
    pub bytes: u64,
    pub threads: usize,
    pub all: Duration,
    /// Waiting for a piece that was not made yet.
    pub waited: Duration,
}

/// Runs `produce` on its own thread and hands every piece it names to `send`, on this one.
pub(crate) fn run<R: Send>(
    threads: usize,
    produce: impl FnOnce(&Link) -> Result<R> + Send,
    mut send: impl FnMut(&Piece, &[u8]) -> Result<()>,
) -> Result<(R, Times)> {
    let start = Instant::now();
    let mut times = Times { threads, ..Default::default() };
    thread::scope(|s| {
        let (pieces, named) = channel::<Piece>();
        let (back, free) = channel();
        for _ in 0..threads + SPARE {
            // (its pages exist once a piece is written)
            back.send(vec![0u8; UPLOAD_CHUNK])?;
        }
        let link = Link { pieces, free, threads };
        let producer = s.spawn(move || produce(&link).map_err(|e| e.to_string()));
        let sent = (|| -> Result<()> {
            loop {
                let t = Instant::now();
                let Ok(piece) = named.recv() else { return Ok(()) };
                let buffer = piece.data.recv().map_err(|_| "a thread that makes weights ended")??;
                times.waited += t.elapsed();
                check_stop()?;
                let bytes = &buffer[..piece.part.bytes() as usize];
                send(&piece, bytes)?;
                times.bytes += piece.part.bytes();
                // (the producer is done when nobody takes it)
                let _ = back.send(buffer);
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

impl Card<'_> {
    /// Uploads the weights `produce` names. The first and the last line of each are read back.
    pub(crate) fn load<R: Send>(self, produce: impl FnOnce(&Link) -> Result<R> + Send) -> Result<R> {
        let Self { session, buffers, lease, live } = self;
        let mut progress = live.weight_upload();
        if let Some(lease) = lease {
            lease.verify()?;
        }
        let (made, t) = run(threads()?, produce, |piece, bytes| {
            let Piece { name, whole, part, .. } = piece;
            let buffer = *buffers.iter().find(|b| b.span().contains(*part)).ok_or_else(|| format!("{name} lies outside the model's memory"))?;
            let at = part.address() - buffer.address();
            if let Some(lease) = lease {
                lease.before_program()?;
            }
            session.upload_range(buffer, at, bytes).map_err(|e| format!("upload {name} at byte {at}: {e}"))?;
            progress.completed(bytes.len());
            for line in ends(*whole, *part) {
                let got = session.download_range(buffer, at + line.start as u64, line.len() as u64)?;
                if got != bytes[line.clone()] {
                    return Err(format!("{name} reads back wrong at byte {}", at + line.start as u64).into());
                }
            }
            Ok(())
        })?;
        eprintln!(
            "[gaudium] weights: {:.2} GiB on the card in {:.1} s ({:.1} s of it waiting for {} packing threads)",
            t.bytes as f64 / (1u64 << 30) as f64,
            t.all.as_secs_f64(),
            t.waited.as_secs_f64(),
            t.threads
        );
        Ok(made)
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
}
