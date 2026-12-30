//! Host memory behind the kept prompts of a Direct engine: conversations the card has lost come
//! back from the worker's own memory instead of being read again.
//!
//! What to save, when a copy back is worth it and which conversation leaves when the budget is
//! full are the shared tier's decisions ([`HostTier`], [`SharedCache`]), the same as on the graph
//! path. This file is the Direct side of it: a [`Copier`] over the session's checked transfers,
//! and [`HostSide`], which [`Snapshots`](super::direct_prefix::Snapshots) asks before it plans a
//! request and tells when one ends. An engine only says how its append-only rows lie
//! ([`SavedRows`]); the state of a kept position is the bytes of its slot.
//!
//! The store lives in the process that owns the card, so it lasts as long as the loaded model. Its
//! budget is the server's `--cache-ram`, which the parent passes in [`BUDGET`].
use super::qwen3::host_tier::{self, Copier, Goal, HostTier, LaneLayout, RowLayout, RowSet, Sums};
use super::qwen3::prefix_cache::{HostStats, ImageId, Plan, PrefixCache};
use crate::{cache_ram::{EngineId, SharedCache}, hostmem};
use crate::synapse::xfer::{Piece, XferStats};
use g2cf_exec::{
    arena::Span,
    runtime::dag::{DagSession, ResidentBuffer},
};
use std::{
    cell::RefCell,
    sync::{
        atomic::{AtomicU64, Ordering::Relaxed},
        mpsc::{sync_channel, Receiver, TryRecvError},
        Arc, Mutex, Weak,
    },
    time::{Duration, Instant},
};

type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;
type Guard<'a> = &'a dyn Fn() -> std::result::Result<(), String>;

/// Bytes of host memory a Direct worker may keep prompts in, set by the server that starts it.
pub(crate) const BUDGET: &str = "GAUDIUM_DIRECT_CACHE_RAM";

/// The budget of a worker of a server whose store is `cache` (`None`: `--cache-ram 0`): what the
/// prompts of the server's other engines have left of it, less what a `table` (bytes) of this load
/// needs of the host's memory. Whether there is room for that table ([`hostmem::share`]). Workers of
/// the same load on `cards` cards share the budget.
// TODO(rusty-bends-overhaul): the server's store and its worker's together hold at most the budget.
pub(super) fn tell(cmd: &mut gaudium_base::process::Command, cache: Option<&Arc<SharedCache>>, table: u64, cards: u64) -> bool {
    let (left, named) = left(cache);
    let left = left / cards.max(1);
    let (fits, n) = if table == 0 { (false, left) } else { share_now(table, left, named) };
    give(cmd, n);
    fits
}

/// Gives the worker `cmd` a budget of `n` bytes.
pub(super) fn give(cmd: &mut gaudium_base::process::Command, n: u64) {
    match n {
        0 => cmd.env_remove(BUDGET),
        n => cmd.env(BUDGET, n.to_string()),
    };
}

/// What the prompts of the server's engines have left of its store's budget, and whether the user named it.
fn left(cache: Option<&Arc<SharedCache>>) -> (u64, bool) {
    let left = cache.map(|c| c.stats()).map_or(0, |s| s.budget_bytes.saturating_sub(s.held_bytes));
    (left, cache.is_some_and(|c| c.is_budget_named()))
}

/// For a load on several cards with one `table` for all: whether there is room for it, and what the prompts
/// of all its cards may take together.
pub(super) fn share(cache: Option<&Arc<SharedCache>>, table: u64) -> (bool, u64) {
    let (left, named) = left(cache);
    share_now(table, left, named)
}

/// [`hostmem::share`] of what the host has now, with the numbers in the log.
fn share_now(table: u64, prompts: u64, named: bool) -> (bool, u64) {
    let host = hostmem::HostMemory::read();
    let free = if host.limits_known() { host.available() } else { 0 };
    let (fits, n) = hostmem::share(free, table, prompts, named);
    let gib = |b: u64| b as f64 / (1u64 << 30) as f64;
    eprintln!(
        "[gaudium] host memory: {:.2} GiB available, {:.2} GiB stay free; the table of {:.2} GiB {}; saved prompts may take {:.2} GiB{}",
        gib(free),
        gib(hostmem::ROOM),
        gib(table),
        if fits { "goes to memory" } else { "does not fit and stays on disk" },
        gib(n),
        if n < prompts { format!(" instead of {:.2}", gib(prompts)) } else { String::new() },
    );
    (fits, n)
}

/// The budget this worker was told ([`tell`]).
fn told() -> std::result::Result<u64, String> {
    match std::env::var(BUDGET) {
        Ok(v) => v.parse().map_err(|_| format!("{BUDGET} must be a number of bytes, not {v:?}")),
        Err(_) => Ok(0),
    }
}

/// Whether the server gave this worker host memory for prompts.
pub(super) fn asked() -> bool {
    told().is_ok_and(|n| n > 0)
}

/// Append-only K/V caches whose rows have one size: chunk after chunk of `chunk_rows` rows, and in
/// a chunk each of `heads` heads holds its rows one after the other, `row_bytes` each. Rows may be
/// permuted within aligned blocks of `block` of them.
#[derive(Clone)]
pub(super) struct SavedRows {
    pub caches: Vec<Span>,
    pub chunk_rows: u64,
    pub heads: u64,
    pub row_bytes: u64,
    pub block: u64,
}

impl SavedRows {
    pub(super) fn layout(&self, tile: u64) -> std::result::Result<RowLayout, String> {
        let bytes = self.caches.first().ok_or("no K/V rows")?.bytes();
        let chunk = self.chunk_rows * self.heads * self.row_bytes;
        if chunk == 0 || self.caches.iter().any(|c| c.bytes() != bytes) {
            return Err("its K/V caches differ in size".into());
        }
        let caches = self.caches.iter().map(|c| c.address()).collect();
        RowLayout::with_block(caches, bytes, bytes / chunk, self.chunk_rows, self.heads, self.row_bytes, tile, self.block)
    }
}

/// Where the kept prompts of one lane of a Direct engine lie.
pub(super) struct LaneRows {
    pub rows: Vec<SavedRows>,
    /// Row 0 of every cache and head of `rows`, in their order, where the lane keeps it apart from
    /// its caches (else none).
    pub first: Vec<Span>,
    /// The state behind each position the lane keeps, in the order of its table's slots.
    pub slots: Vec<Vec<Span>>,
}

impl LaneRows {
    pub(super) fn layout(&self, tile: u64) -> std::result::Result<LaneLayout, String> {
        let mut first = self.first.iter().map(|s| s.address());
        let part = |p: &SavedRows| {
            let rows = p.layout(tile)?;
            if self.first.is_empty() {
                return Ok(rows);
            }
            rows.with_first_row(first.by_ref().take(p.caches.len() * p.heads as usize).collect())
        };
        let rows = RowSet::new(self.rows.iter().map(part).collect::<std::result::Result<_, String>>()?)?;
        if first.next().is_some() {
            return Err("more first rows than heads".into());
        }
        let slots = self.slots.iter().map(|s| s.iter().map(|s| (s.address(), s.bytes())).collect()).collect();
        Ok(LaneLayout { names: Vec::new(), rows, slots, ring: Vec::new() })
    }
}

/// Reads and writes of device memory while the card is idle.
pub(super) trait Port {
    /// Gives `each` the `bytes` bytes at `dev`, in parts of any size one after another.
    fn read(&mut self, dev: u64, bytes: u64, each: &mut dyn FnMut(&[u8])) -> std::result::Result<(), String>;
    fn write(&mut self, dev: u64, data: &[u8]) -> std::result::Result<(), String>;
}

struct SessionPort<'a> {
    session: &'a mut DagSession,
    /// The allocations the rows and the slots lie in.
    areas: &'a [ResidentBuffer],
    guard: Guard<'a>,
}

/// The allocation of `areas` (address and bytes each) that holds byte `dev`, where in it that is, and
/// how many of the `bytes` bytes from there on lie in it. What moves together may cross from one
/// allocation into its neighbour.
// TODO(rusty-bends-overhaul): a range is only moved inside allocations that together hold all of it.
fn within(areas: impl IntoIterator<Item = (u64, u64)>, dev: u64, bytes: u64) -> std::result::Result<(usize, u64, u64), String> {
    areas
        .into_iter()
        .enumerate()
        .find_map(|(i, (from, n))| dev.checked_sub(from).filter(|&at| at < n).map(|at| (i, at, bytes.min(n - at))))
        .ok_or_else(|| "a saved range lies outside its allocations".into())
}

/// Refuses the first of `buffers` (its name, address and bytes) that a copy to or from the allocations
/// `areas` would refuse: found out as a model loads, and not by the first request that saves a prompt or
/// brings one back.
// TODO(rusty-bends-overhaul): no copy of a buffer that passed is refused for where it lies.
pub(super) fn covered(areas: &[(u64, u64)], buffers: impl IntoIterator<Item = (String, u64, u64)>) -> std::result::Result<(), String> {
    for (name, at, size) in buffers {
        let (mut dev, mut bytes) = (at, size);
        while bytes > 0 {
            let refused = |e| {
                let areas: Vec<String> = areas.iter().map(|(at, n)| format!("{n} bytes at {at:#x}")).collect();
                format!("{name}, {size} bytes at {at:#x}: {e} ({})", areas.join(", "))
            };
            let (_, _, n) = within(areas.iter().copied(), dev, bytes).map_err(refused)?;
            (dev, bytes) = (dev + n, bytes - n);
        }
    }
    Ok(())
}

/// Where the allocations lie, for [`covered`].
pub(super) fn extents(areas: &[ResidentBuffer]) -> Vec<(u64, u64)> {
    areas.iter().map(|a| (a.span().address(), a.span().bytes())).collect()
}

/// `spans` for [`covered`], named after `what` they are.
pub(super) fn named<'a>(what: &'a str, spans: impl IntoIterator<Item = &'a Span> + 'a) -> impl Iterator<Item = (String, u64, u64)> + 'a {
    spans.into_iter().enumerate().map(move |(i, s)| (format!("{what} {i}"), s.address(), s.bytes()))
}

impl SessionPort<'_> {
    fn at(&self, dev: u64, bytes: u64) -> std::result::Result<(ResidentBuffer, u64, u64), String> {
        let spans = self.areas.iter().map(|a| (a.span().address(), a.span().bytes()));
        within(spans, dev, bytes).map(|(i, at, n)| (self.areas[i], at, n))
    }
}

impl Port for SessionPort<'_> {
    fn read(&mut self, mut dev: u64, mut bytes: u64, each: &mut dyn FnMut(&[u8])) -> std::result::Result<(), String> {
        while bytes > 0 {
            (self.guard)()?;
            let (area, at, n) = self.at(dev, bytes)?;
            let take = |piece: &[u8]| {
                each(piece);
                Ok(())
            };
            self.session.consume_range(area, at, n, take).map_err(|e| e.to_string())?;
            (dev, bytes) = (dev + n, bytes - n);
        }
        Ok(())
    }

    fn write(&mut self, mut dev: u64, mut data: &[u8]) -> std::result::Result<(), String> {
        while !data.is_empty() {
            (self.guard)()?;
            let (area, at, n) = self.at(dev, data.len() as u64)?;
            let (now, rest) = data.split_at(n as usize);
            self.session.upload_range(area, at, now).map_err(|e| e.to_string())?;
            (dev, data) = (dev + n, rest);
        }
        Ok(())
    }
}

/// Bytes one transfer to the card moves at most: the session's staging buffer.
const TRANSFER: u64 = 8 << 20;
/// Bytes of what comes from the card that one mover gets at once. All buffers in use together stay in the
/// processor's caches, and few pages are touched for the first time: with 8 MiB a copy of 320 MiB took half
/// as long again.
const BUFFER: u64 = 2 << 20;
/// Bytes whose pieces are sorted and joined together. A waiting request is noticed between two
/// of these windows, and what a finished one copied is kept.
const WINDOW: u64 = 64 << 20;
/// Bytes one checksum covers: a piece is cut at multiples of this from its own start, so that a
/// save and a restore cut it alike.
const ATOM: u64 = 1 << 20;

/// The pieces `from..` of one window: at least one, and no more than [`WINDOW`] bytes otherwise.
fn window(pieces: &[Piece], from: usize) -> usize {
    let mut bytes = 0;
    let n = pieces[from..].iter().take_while(|p| {
        bytes += p.len as u64;
        bytes <= WINDOW
    });
    from + n.count().max(1)
}

/// Bytes of piece `piece` from its byte `off` on, an [`ATOM`] at most.
struct Part {
    piece: usize,
    off: u64,
    host: *mut u8,
    len: usize,
}

/// A device range and the parts of pieces that lie in it one after another.
struct Run {
    dev: u64,
    bytes: u64,
    parts: Vec<Part>,
}

/// `pieces` as device ranges of at most `most` bytes: neighbours on the card move together,
/// wherever their host bytes are.
// TODO(rusty-bends-overhaul): the runs cover each byte of the pieces once, and no other byte.
fn runs(pieces: &[Piece], most: u64) -> Vec<Run> {
    let mut order: Vec<(usize, &Piece)> = pieces.iter().enumerate().filter(|(_, p)| p.len > 0).collect();
    order.sort_by_key(|(_, p)| p.dev);
    let mut out: Vec<Run> = Vec::new();
    for (piece, p) in order {
        let mut off = 0;
        while off < p.len as u64 {
            let dev = p.dev + off;
            let n = (p.len as u64 - off).min(ATOM);
            if !out.last().is_some_and(|r| r.dev + r.bytes == dev && r.bytes + n <= most) {
                out.push(Run { dev, bytes: 0, parts: Vec::new() });
            }
            let run = out.last_mut().expect("a run was just opened");
            // SAFETY: `off + n <= p.len`, the bytes behind `p.host`.
            run.parts.push(Part { piece, off, host: unsafe { p.host.add(off as usize) }, len: n as usize });
            run.bytes += n;
            off += n;
        }
    }
    out
}

/// `runs` that touch as one read of the card each: where it begins, its bytes, and its runs.
// TODO(rusty-bends-overhaul): every run is in one read, and the runs of a read fill it in their order.
fn reads(runs: Vec<Run>) -> Vec<(u64, u64, Vec<Run>)> {
    let mut out: Vec<(u64, u64, Vec<Run>)> = Vec::new();
    for run in runs {
        match out.last_mut().filter(|r| r.0 + r.1 == run.dev) {
            Some(r) => {
                r.1 += run.bytes;
                r.2.push(run);
            }
            None => out.push((run.dev, run.bytes, vec![run])),
        }
    }
    out
}

/// Threads that move bytes between the transfers' buffers and the store while the session's thread
/// runs the next transfer: new store pages are touched for the first time here, which costs more
/// than the transfer.
const MOVERS: usize = 4;

/// The tier's copies through a [`Port`].
pub(super) struct PortCopier<P>(pub P);

/// Runs `work` with the copies between host memory and the allocations `areas` of `session`, whose
/// card is idle.
pub(super) fn with_copies(session: &mut DagSession, areas: &[ResidentBuffer], guard: Guard, work: Copies) -> Result<()> {
    work(&mut PortCopier(SessionPort { session, areas, guard }))
}

/// Work between two steps of a card that moves rows or states to or from host memory.
pub(super) type Copies<'a> = &'a mut dyn FnMut(&mut dyn Copier) -> Result<()>;

/// Host ranges on their way to another thread.
struct Parts(Vec<Part>);
// SAFETY: a piece's host range is live store memory that the caller of the copy holds, apart from
// every other piece's, and is touched by the one thread that has the piece.
unsafe impl Send for Parts {}

/// The checksums of the pieces of one copy while its threads add to them, and the time that takes.
// The bytes are summed outside the store: before they are written to it, and after they were read
// from it. A sum of what the store holds would take a cell that always reads wrong for right.
struct Summing {
    pieces: Vec<AtomicU64>,
    ns: AtomicU64,
}

impl Summing {
    fn new(pieces: usize) -> Self {
        Self { pieces: (0..pieces).map(|_| AtomicU64::new(0)).collect(), ns: AtomicU64::new(0) }
    }

    /// Adds the bytes of a part of the piece `first + p.piece`.
    // TODO(rusty-bends-overhaul): the sum of a piece does not depend on the order of its parts, and
    // changes when the checksum of one part does.
    fn add(&self, first: usize, p: &Part, data: &[u8]) {
        let t0 = Instant::now();
        let sum = host_tier::mix64(p.off / ATOM ^ host_tier::bytes_sum(data));
        self.pieces[first + p.piece].fetch_add(sum, Relaxed);
        self.ns.fetch_add(t0.elapsed().as_nanos() as u64, Relaxed);
    }

    /// The sums of the first `n` pieces, and the thread time they took in seconds.
    fn done(self, n: usize) -> (Sums, f64) {
        (self.pieces.into_iter().take(n).map(AtomicU64::into_inner).collect(), self.ns.into_inner() as f64 / 1e9)
    }
}

/// The checksum of a block of the store that pieces of `lens` bytes fill, from its bytes: what the
/// store keeps when the card's copies fill it with the same pieces.
// TODO(rusty-bends-overhaul): it equals the one a copy of the same bytes gives, whatever its order.
pub(super) fn sum_block(data: &[u8], lens: &[usize]) -> Option<u64> {
    let mut at = 0;
    let sums: Vec<u64> = lens.iter().map(|&n| {
        let own = &data[at..at + n];
        at += n;
        let atoms = own.chunks(ATOM as usize).enumerate();
        atoms.fold(0u64, |all, (i, a)| all.wrapping_add(host_tier::mix64(i as u64 ^ host_tier::bytes_sum(a))))
    }).collect();
    host_tier::block_sum(&sums, 0, sums.len())
}

impl Parts {
    /// Writes `data`, the bytes of the parts one after another, to where they belong.
    fn fill(&self, data: &[u8], sums: &Summing, first: usize) {
        let mut at = 0;
        for p in &self.0 {
            let own = &data[at..at + p.len];
            sums.add(first, p, own);
            // SAFETY: see the type; `own` has the length of the part.
            unsafe { std::ptr::copy_nonoverlapping(own.as_ptr(), p.host, p.len) };
            at += p.len;
        }
    }

    /// The bytes of the parts, one after another.
    fn gather(&self, sums: &Summing, mut out: Vec<u8>) -> Vec<u8> {
        for p in &self.0 {
            let at = out.len();
            // SAFETY: see the type; the store changes nothing while it is read.
            out.extend_from_slice(unsafe { std::slice::from_raw_parts(p.host as *const u8, p.len) });
            sums.add(0, p, &out[at..]);
        }
        out
    }
}

/// Buffers of one size of the transfers that are done, for the next ones: a new one is touched page by
/// page for the first time.
struct Buffers {
    free: Mutex<Vec<Vec<u8>>>,
    bytes: u64,
}

/// The buffers one way that are in use at once: each mover fills one and has one waiting, and the
/// session's thread has one.
const AT_ONCE: usize = 2 * MOVERS + 1;

impl Buffers {
    /// Buffers of `bytes` each.
    fn of(bytes: u64) -> Self {
        Self { free: Mutex::default(), bytes }
    }

    /// An empty buffer. The lock is held to take one from a list, never during a copy.
    // TODO(rusty-bends-overhaul): a buffer is in one place at a time, and holds nothing when taken.
    fn take(&self) -> Vec<u8> {
        self.free.lock().unwrap_or_else(|e| e.into_inner()).pop().unwrap_or_else(|| Vec::with_capacity(self.bytes as usize))
    }

    // TODO(rusty-bends-overhaul): at most AT_ONCE buffers of at most `bytes` bytes each are kept.
    fn give(&self, mut buffer: Vec<u8>) {
        buffer.clear();
        let mut free = self.free.lock().unwrap_or_else(|e| e.into_inner());
        if free.len() < AT_ONCE && buffer.capacity() as u64 <= self.bytes {
            free.push(buffer);
        }
    }
}

/// The transfers' buffers between two copies. [`HostSide`] owns them, so they go when its model does.
/// An allocator may give a buffer of this size back to the system each time and fetch new pages for the
/// next copy: 14,000 page faults for a prompt of 32,768 tokens in a native build (#1107).
struct Kept {
    to_host: Buffers,
    to_device: Buffers,
}

/// Host bytes a load keeps for its copies at most, on each of its cards.
pub(crate) const KEPT_BYTES: u64 = AT_ONCE as u64 * (BUFFER + TRANSFER);

thread_local! {
    /// The ones of the load whose session this thread has.
    static KEPT: RefCell<Weak<Kept>> = const { RefCell::new(Weak::new()) };
}

impl Kept {
    /// Those of this thread's load. Without an owner they last as long as the caller has them.
    fn here() -> Arc<Self> {
        KEPT.with(|kept| {
            let mut kept = kept.borrow_mut();
            kept.upgrade().unwrap_or_else(|| {
                let new = Arc::new(Self { to_host: Buffers::of(BUFFER), to_device: Buffers::of(TRANSFER) });
                *kept = Arc::downgrade(&new);
                new
            })
        })
    }
}

// Both ways each mover has every [`MOVERS`]th run and a channel of its own, so the runs keep their
// order without a lock, and at most two of them wait for each mover.
impl<P: Port> Copier for PortCopier<P> {
    // TODO(rusty-bends-overhaul): pieces are reported as copied only once their bytes lie in the
    // store (the scope ends after its movers).
    fn to_host(&mut self, pieces: &[Piece], stop: &mut dyn FnMut() -> bool) -> std::result::Result<(usize, XferStats, Sums), String> {
        let (t0, mut st, mut done) = (Instant::now(), XferStats::default(), 0);
        let summing = Summing::new(pieces.len());
        let kept = Kept::here();
        let (sums, buffers) = (&summing, &kept.to_host);
        crate::threads::scope_result(|scope| {
            let movers: Vec<_> = (0..MOVERS)
                .map(|_| {
                    let (tx, rx) = crate::threads::sync_channel::<(Vec<u8>, Parts, usize)>(1);
                    let worker = scope.spawn(move || {
                        rx.iter().for_each(|(data, parts, first)| {
                            parts.fill(&data, sums, first);
                            buffers.give(data);
                        })
                    });
                    (worker, tx)
                })
                .collect();
            let mut next = movers.iter().cycle();
            while done < pieces.len() && !stop() {
                let end = window(pieces, done);
                for (dev, bytes, fills) in reads(runs(&pieces[done..end], BUFFER)) {
                    let mut fills = fills.into_iter();
                    let (mut fill, mut data, mut sent) = (fills.next(), buffers.take(), Ok(()));
                    self.0.read(dev, bytes, &mut |mut part| {
                        while let Some(run) = fill.as_ref().filter(|_| !part.is_empty()) {
                            let (now, rest) = part.split_at(part.len().min(run.bytes as usize - data.len()));
                            data.extend_from_slice(now);
                            part = rest;
                            if data.len() as u64 == run.bytes {
                                let (full, parts) = (std::mem::take(&mut data), std::mem::replace(&mut fill, fills.next()));
                                let (worker, to) = next.next().expect("there are movers");
                                sent = std::mem::replace(&mut sent, Ok(())).and(crate::threads::send_to(worker, to, (full, Parts(parts.map_or(Vec::new(), |r| r.parts)), done)));
                                if fill.is_some() {
                                    data = buffers.take();
                                }
                            }
                        }
                    })?;
                    sent.map_err(|_| "a copy thread ended")?;
                    if fill.is_some() {
                        return Err("a device read came back short".to_string());
                    }
                    st.bytes += bytes;
                    st.commands += 1;
                }
                done = end;
            }
            Ok::<_, String>(())
        })?;
        st.wall_s = t0.elapsed().as_secs_f64();
        let (sums, s) = summing.done(done);
        st.sum_s = s;
        Ok((done, st, sums))
    }

    // TODO(rusty-bends-overhaul): behind it no transfer runs and no thread holds a piece, also when `stop` cut it
    // short: each write is on the card before the next one, and the scope ends after its movers.
    fn to_device(&mut self, pieces: &[Piece], stop: &mut dyn FnMut() -> bool) -> std::result::Result<(bool, XferStats, Sums), String> {
        let (t0, mut st, mut whole) = (Instant::now(), XferStats::default(), true);
        let summing = Summing::new(pieces.len());
        let kept = Kept::here();
        let (sums, buffers) = (&summing, &kept.to_device);
        crate::threads::scope_result(|scope| {
            let mut places = Vec::new();
            let mut shares: Vec<Vec<Parts>> = (0..MOVERS).map(|_| Vec::new()).collect();
            for (i, run) in runs(pieces, TRANSFER).into_iter().enumerate() {
                places.push((run.dev, run.bytes));
                shares[i % MOVERS].push(Parts(run.parts));
            }
            let movers: Vec<_> = shares
                .into_iter()
                .map(|share| {
                    let (tx, rx) = sync_channel(1);
                    // (a failed transfer closes the channels, and the movers end)
                    scope.spawn(move || share.into_iter().try_for_each(|parts| tx.send(parts.gather(sums, buffers.take()))));
                    rx
                })
                .collect();
            for (i, (dev, bytes)) in places.into_iter().enumerate() {
                if stop() {
                    whole = false;
                    break;
                }
                let data = crate::threads::recv(&movers[i % MOVERS]).map_err(|_| "a copy thread ended")?;
                let sent = Instant::now();
                self.0.write(dev, &data)?;
                st.wait_s += sent.elapsed().as_secs_f64();
                buffers.give(data);
                st.bytes += bytes;
                st.commands += 1;
            }
            Ok::<_, String>(())
        })?;
        st.wall_s = t0.elapsed().as_secs_f64();
        let (sums, s) = summing.done(pieces.len());
        st.sum_s = s;
        Ok((whole, st, sums))
    }
}

/// The running request, for the tier's record of it.
struct Running {
    resume: u64,
    started: Instant,
    /// Rows of its prompt that were read, and in how long.
    read: Option<(u64, f64)>,
    /// They are for a turn that may never come.
    ahead: bool,
}

/// The host side of one lane's kept prompts. The lanes of a load share one store.
pub(super) struct HostSide {
    tier: HostTier,
    store: Arc<SharedCache>,
    areas: Vec<ResidentBuffer>,
    /// Rows the caches hold: generation may write any of them behind its prompt.
    rows: u64,
    run: Option<Running>,
    /// Its share in the buffers of the load's copies.
    _kept: Arc<Kept>,
}

impl HostSide {
    /// The host side of an engine whose kept positions are the `slots`, in tiles of `tile` rows,
    /// within the budget its server gave it. `None`, with a line that says why, when it has none.
    /// `areas`: the allocations the rows and the slots lie in.
    pub(super) fn open(
        session: &mut DagSession,
        parts: &[SavedRows],
        slots: &[Span],
        tile: u64,
        areas: Vec<ResidentBuffer>,
        guard: Guard,
    ) -> Result<Option<Self>> {
        let lane = LaneRows { rows: parts.to_vec(), first: Vec::new(), slots: slots.iter().map(|&s| vec![s]).collect() };
        Ok(Self::open_lanes(session, &[lane], tile, areas, guard)?.and_then(|mut lanes| lanes.pop()))
    }

    /// The same for an engine of several lanes: one side for each, in lane order. A prompt that one
    /// lane saved comes back into any of them.
    pub(super) fn open_lanes(
        session: &mut DagSession,
        lanes: &[LaneRows],
        tile: u64,
        areas: Vec<ResidentBuffer>,
        guard: Guard,
    ) -> Result<Option<Vec<Self>>> {
        let budget = told()?;
        if budget == 0 {
            return Ok(None);
        }
        if !super::direct_lanes::stores(lanes.len() as u64) {
            eprintln!("[cache-ram] off for this engine: {}=0 keeps the prompts of several lanes in the lanes alone", super::direct_lanes::STORES);
            return Ok(None);
        }
        let extents = extents(&areas);
        let lie = lanes.iter().try_for_each(|l| {
            covered(&extents, named("saved rows of layer cache", l.rows.iter().flat_map(|p| &p.caches)))?;
            covered(&extents, named("first row of layer cache", &l.first))?;
            covered(&extents, named("kept state", l.slots.iter().flatten()))
        });
        let sides = lie.and_then(|()| Self::lanes_of(budget, lanes, tile, &areas, &mut PortCopier(SessionPort { session, areas: &areas, guard })));
        // (a refused buffer leaves the card as it was; a failed copy taints the session, and the
        // load's next step reports that)
        Ok(sides.map_err(|why| eprintln!("[cache-ram] off for this engine: {why}")).ok())
    }

    // TODO(rusty-bends-overhaul): lanes share a store only when their rows and states are laid out
    // alike, so that an entry means the same in each.
    pub(super) fn lanes_of(
        budget: u64,
        lanes: &[LaneRows],
        tile: u64,
        areas: &[ResidentBuffer],
        copier: &mut dyn Copier,
    ) -> std::result::Result<Vec<Self>, String> {
        let layouts = lanes.iter().map(|l| l.layout(tile)).collect::<std::result::Result<Vec<_>, _>>()?;
        let layout = layouts.first().ok_or("it has no lane")?.fingerprint();
        if let Some(i) = layouts.iter().position(|l| l.fingerprint() != layout) {
            return Err(format!("lane {i}'s caches differ from lane 0's"));
        }
        // (one engine fills this store, so its layout is all that tells entries apart)
        let id = host_tier::identity_of("Direct", &layout);
        let store = Arc::new(SharedCache::new(budget, 0, true, true).budget_named(true));
        let layouts_len = layouts.len();
        let kept = Kept::here();
        let mut sides: Vec<Self> = Vec::with_capacity(layouts_len);
        for lane in layouts {
            let rows = lane.rows.tiles() * tile;
            let mut tier = HostTier::new(Arc::clone(&store), id, lane.rows, lane.slots, lane.ring, true);
            match sides.first() {
                Some(first) => {
                    tier = tier.sharing_writes_of(&first.tier);
                    tier.set_rates(first.tier.rates());
                }
                None => tier.calibrate(copier)?,
            }
            sides.push(Self {
                tier,
                store: Arc::clone(&store),
                areas: areas.to_vec(),
                rows,
                run: None,
                _kept: Arc::clone(&kept),
            });
        }
        let tier = &sides[0].tier;
        let (per_row, per_state) = tier.bytes_per_row_and_state();
        let gib = |b: u64| b as f64 / (1u64 << 30) as f64;
        let shared = if sides.len() > 1 { format!(", shared by {} lanes", sides.len()) } else { String::new() };
        eprintln!(
            "[cache-ram] on: {:.2} GiB of host memory for prompts the card no longer holds{shared}; {:.1} KiB per saved row + {:.1} MiB per kept position; measured {:.2} GiB/s to host, {:.2} GiB/s to the device",
            gib(budget),
            per_row as f64 / 1024.0,
            per_state as f64 / (1u64 << 20) as f64,
            gib(tier.rates().to_host),
            gib(tier.rates().to_device),
        );
        Ok(sides)
    }

    /// Before the request's plan: [`HostTier::begin_request`], with the row a parked prompt
    /// `offer`s to resume at. `may_save`: what the card holds is a state any later request can
    /// take.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn begin(
        &mut self,
        session: &mut DagSession,
        table: &mut PrefixCache,
        prompt: &[i32],
        images: &[ImageId],
        wanted: bool,
        may_save: bool,
        offer: u64,
        guard: Guard,
    ) -> Result<Option<(u64, u64)>> {
        if !may_save {
            self.tier.leave_unsaved();
        }
        let areas = std::mem::take(&mut self.areas);
        let brought = self.begin_with(&mut PortCopier(SessionPort { session, areas: &areas, guard }), table, prompt, images, wanted, offer);
        self.areas = areas;
        brought
    }

    /// The same, of rows any later request can take, through `copier`.
    pub(super) fn begin_with(
        &mut self,
        copier: &mut dyn Copier,
        table: &mut PrefixCache,
        prompt: &[i32],
        images: &[ImageId],
        wanted: bool,
        offer: u64,
    ) -> Result<Option<(u64, u64)>> {
        self.run = None;
        self.tier.set_park_offer(offer);
        Ok(self.tier.begin_request(table, copier, prompt, images, wanted, false)?)
    }

    /// The row a saved prompt could take a request on from.
    pub(super) fn offers(&self, table: &PrefixCache, prompt: &[i32], images: &[ImageId], wanted: bool) -> u64 {
        self.tier.offers(table, prompt, images, wanted)
    }

    /// Rows on the card were just replaced by a copy from a parking slot or a file.
    // TODO(rusty-bends-overhaul): after it no row on the card is taken to equal a saved one.
    pub(super) fn rows_replaced(&mut self) {
        self.tier.rows_replaced(self.rows);
    }

    /// A request came whose prompt has not begun.
    pub(super) fn not_begun(&mut self) {
        self.tier.not_begun();
    }

    /// The request reads its prompt from row `resume` on; `ahead`: for a turn that may never come.
    pub(super) fn started(&mut self, resume: u64, ahead: bool) {
        self.run = Some(Running { resume, started: Instant::now(), read: None, ahead });
    }

    /// The request's prompt is read up to `rows`: what follows is no prompt time.
    pub(super) fn read(&mut self, rows: u64) {
        if let Some(r) = self.run.as_mut().filter(|r| r.read.is_none()) {
            r.read = Some((rows.saturating_sub(r.resume), r.started.elapsed().as_secs_f64()));
        }
    }

    /// One more prompt tile, of `rows` rows, took `took`: of an engine that does other work between
    /// two of them.
    pub(super) fn read_tile(&mut self, rows: u64, took: Duration) {
        if let Some(r) = &mut self.run {
            let (n, s) = r.read.unwrap_or_default();
            r.read = Some((n + rows, s + took.as_secs_f64()));
        }
    }

    /// The request ended.
    // TODO(rusty-bends-overhaul): every row from the resume position on counts as written, so no
    // entry is taken to equal rows a prompt or an answer wrote over.
    pub(super) fn ended(&mut self, ok: bool) {
        if let Some(r) = self.run.take_if(|r| r.ahead) {
            return self.tier.end_ahead(ok, r.resume, self.rows);
        }
        let (resume, (rows, s)) = self.run.take().map_or((0, (0, 0.0)), |r| (r.resume, r.read.unwrap_or_default()));
        self.tier.end_request(ok, resume, self.rows, rows, s);
    }

    /// While the card has nothing to do: saves what host memory lacks of the held prompt. Gives
    /// way once `stop` says a request waits, and goes on at the next call.
    pub(super) fn idle(&mut self, session: &mut DagSession, table: &PrefixCache, stop: &mut dyn FnMut() -> bool, guard: Guard) -> Result<()> {
        if self.has_unsaved() && host_tier::idle_long_enough(stop) {
            self.tier.save(table, &mut PortCopier(SessionPort { session, areas: &self.areas, guard }), stop)?;
        }
        Ok(())
    }

    /// Copies of a mock card count as fast ones and its prompts as slowly read, however busy the machine
    /// is that runs the test: a prompt it is to lose is always saved, and whole.
    #[cfg(test)]
    pub(super) fn fast_copies(mut self) -> Self {
        self.tier.fix_rates(host_tier::Rates { to_host: 100 << 30, to_device: 100 << 30, prefill_rows: 1 });
        self
    }

    /// The card holds something host memory lacks.
    pub(super) fn has_unsaved(&self) -> bool {
        self.tier.has_unsaved()
    }

    /// Saves it, until `stop`: the caller has seen that the card is idle.
    pub(super) fn save(&mut self, copier: &mut dyn Copier, table: &PrefixCache, stop: &mut dyn FnMut() -> bool) -> Result<()> {
        self.tier.save(table, copier, stop)?;
        Ok(())
    }

    /// Whether a request with this prompt would have something of the held one saved before it begins,
    /// and one slice of that save, of about `bytes`.
    pub(super) fn saves_first(&self, table: &PrefixCache, prompt: &[i32], images: &[ImageId], wanted: bool) -> bool {
        self.tier.saves_first(table, prompt, images, wanted)
    }

    pub(super) fn save_slice(&mut self, copier: &mut dyn Copier, table: &PrefixCache, bytes: u64) -> Result<()> {
        Ok(self.tier.save_slice(table, copier, bytes)?)
    }

    /// The part of a prompt behind the running request that `goal` asks for ([`HostTier::save_behind`]).
    pub(super) fn save_behind(&mut self, copier: &mut dyn Copier, goal: Goal) -> Result<()> {
        Ok(self.tier.save_behind(copier, goal, &mut || false)?)
    }

    /// For an engine that calls [`Self::before`] in front of all it writes.
    pub(super) fn saving_behind(mut self) -> Self {
        self.tier = self.tier.saving_behind();
        self
    }

    /// Before the card writes to its rows below `rows` (in tiles of `tile`), to kept slot `slot` or to
    /// both: what is there and still to come goes to host memory first.
    pub(super) fn before(&mut self, session: &mut DagSession, tile: u64, rows: u64, slot: Option<usize>, guard: Guard) -> Result<()> {
        if self.has_behind() {
            let copier = &mut PortCopier(SessionPort { session, areas: &self.areas, guard });
            self.tier.save_behind(copier, Goal::Tiles(rows.div_ceil(tile.max(1))), &mut || false)?;
            if let Some(slot) = slot {
                self.tier.before_slot(copier, slot)?;
            }
        }
        Ok(())
    }

    /// About `bytes` of what is left of such a prompt.
    pub(super) fn save_rest(&mut self, session: &mut DagSession, bytes: u64, guard: Guard) -> Result<()> {
        let copier = &mut PortCopier(SessionPort { session, areas: &self.areas, guard });
        Ok(self.tier.save_behind(copier, Goal::Rest(bytes), &mut || false)?)
    }

    pub(super) fn has_behind(&self) -> bool {
        self.tier.has_behind()
    }

    pub(super) fn before_slot(&mut self, copier: &mut dyn Copier, slot: usize) -> Result<()> {
        Ok(self.tier.before_slot(copier, slot)?)
    }

    /// `plan` of `table`, for a prompt of `rows` rows still to be read, writes over as few positions as it
    /// can do with that a prompt behind still lacks in host memory.
    pub(super) fn spare(&mut self, table: &mut PrefixCache, plan: &mut Plan, rows: u64) {
        if self.has_behind() {
            self.tier.spare_one(&table.may_write(plan));
            table.spare_slots(plan, |slot| self.tier.behind_needs(slot), self.tier.quick_states(rows));
        }
    }

    pub(super) fn save_for(&mut self, copier: &mut dyn Copier, prompt: &[i32], images: &[ImageId], offer: u64) -> Result<()> {
        Ok(self.tier.save_for(copier, prompt, images, offer)?)
    }

    /// The same for what comes back of a saved prompt: whether more than a slice of `bytes` is to be
    /// copied into the lane, and one slice of it.
    pub(super) fn restores_first(&mut self, table: &PrefixCache, prompt: &[i32], images: &[ImageId], wanted: bool, offer: u64, bytes: u64) -> bool {
        self.tier.restores_first(table, prompt, images, wanted, offer, bytes)
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn restore_slice(&mut self, copier: &mut dyn Copier, table: &mut PrefixCache, prompt: &[i32], images: &[ImageId], wanted: bool, offer: u64, bytes: u64) -> Result<()> {
        Ok(self.tier.restore_slice(table, copier, prompt, images, wanted, offer, bytes)?)
    }

    /// The store the lanes share, and how this one's entries lie in it ([`HostTier::parts`]).
    pub(super) fn shelf(&self) -> (&Arc<SharedCache>, EngineId, &RowSet, &[(u64, u64)]) {
        let (id, rows, state) = self.tier.parts();
        (&self.store, id, rows, state)
    }

    /// What the worker tells its server of its host memory.
    pub(super) fn stats(&self) -> HostStats {
        HostStats::new(&self.store.stats(), &self.tier.facts())
    }
}

/// Whether no request came for a moment, so that work for later ones may start (`stop`: one waits).
pub(super) fn idle_long_enough(stop: &mut dyn FnMut() -> bool) -> bool {
    host_tier::idle_long_enough(stop)
}

/// The next request of a card thread (`None`: no more will come). While none waits, `idle` runs;
/// the test it is given says that one has arrived.
// TODO(rusty-bends-overhaul): every request received is returned, once and in order.
pub(super) fn next_request<T>(requests: &Receiver<T>, idle: impl FnOnce(&mut dyn FnMut() -> bool) -> Result<()>) -> Result<Option<T>> {
    let mut next = None;
    let mut closed = false;
    idle(&mut || {
        if next.is_none() && !closed {
            match requests.try_recv() {
                Ok(r) => next = Some(r),
                Err(TryRecvError::Empty) => {}
                Err(TryRecvError::Disconnected) => closed = true,
            }
        }
        next.is_some() || closed
    })?;
    Ok(match next {
        None if !closed => crate::threads::recv(requests).ok(),
        next => next,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use g2cf_exec::arena::Arena;

    /// Device memory from `base` on.
    struct Memory {
        base: u64,
        bytes: Vec<u8>,
        largest: u64,
        moves: usize,
    }

    impl Port for &mut Memory {
        fn read(&mut self, dev: u64, bytes: u64, each: &mut dyn FnMut(&[u8])) -> std::result::Result<(), String> {
            (self.largest, self.moves) = (self.largest.max(bytes), self.moves + 1);
            let at = (dev - self.base) as usize;
            // (parts that end nowhere near the end of a buffer)
            self.bytes[at..at + bytes as usize].chunks(700_001).for_each(each);
            Ok(())
        }
        fn write(&mut self, dev: u64, data: &[u8]) -> std::result::Result<(), String> {
            (self.largest, self.moves) = (self.largest.max(data.len() as u64), self.moves + 1);
            let at = (dev - self.base) as usize;
            self.bytes[at..at + data.len()].copy_from_slice(data);
            Ok(())
        }
    }

    const BASE: u64 = 0x1001_6000_8000_0000;

    fn layout(tile: u64) -> RowSet {
        let slab = Arena::hbm(BASE, 64 << 20).unwrap().backing();
        // 2 chunks x 4,096 rows: two caches of 2 heads x 64 bytes, and two of 256 bytes in one run
        let part = |from: u64, heads: u64, row: u64| {
            let bytes = 2 * 4096 * heads * row;
            let caches = (0..2).map(|i| slab.subspan(from + i * bytes, bytes).unwrap()).collect();
            SavedRows { caches, chunk_rows: 4096, heads, row_bytes: row, block: 128 }.layout(tile).unwrap()
        };
        RowSet::new(vec![part(0, 2, 64), part(8 << 20, 1, 256)]).unwrap()
    }

    /// Allocations that touch are moved one after the other, and nothing outside them is.
    #[test]
    fn a_move_across_allocations_that_touch_is_cut_where_one_ends() {
        // two that touch, listed in any order, and one apart from them
        let areas = [(BASE + 4096, 8192), (BASE, 4096), (BASE + 16384, 128)];
        let cut = |mut dev: u64, mut bytes: u64| {
            let mut out = Vec::new();
            while bytes > 0 {
                let (i, at, n) = within(areas, dev, bytes)?;
                out.push((i, at, n));
                (dev, bytes) = (dev + n, bytes - n);
            }
            Ok::<_, String>(out)
        };
        assert_eq!(cut(BASE + 4000, 8288).unwrap(), [(1, 4000, 96), (0, 0, 8192)]);
        assert_eq!(cut(BASE + 128, 256).unwrap(), [(1, 128, 256)]);
        assert_eq!(cut(BASE + 16384, 128).unwrap(), [(2, 0, 128)]);
        let named = |dev, bytes| [("state 0".to_string(), BASE, 64), ("state 1".to_string(), dev, bytes)];
        for (dev, bytes) in [(BASE + 4000, 8288), (BASE + 128, 256), (BASE + 16384, 128)] {
            covered(&areas, named(dev, bytes)).unwrap();
        }
        for (dev, bytes) in [(BASE + 4096, 8193), (BASE + 16384, 129), (BASE - 128, 128), (BASE + 12288, 128), (u64::MAX - 63, 128)] {
            assert!(cut(dev, bytes).unwrap_err().contains("outside its allocations"), "{dev:#x}");
            // (it says which buffer, with its whole size)
            let why = covered(&areas, named(dev, bytes)).unwrap_err();
            assert!(why.starts_with(&format!("state 1, {bytes} bytes at {dev:#x}: ")), "{why}");
        }
    }

    /// Where the buffers of one way that wait for the next copy lie.
    fn places(b: &Buffers) -> Vec<usize> {
        b.free.lock().unwrap().iter().map(|v| v.as_ptr() as usize).collect()
    }

    #[test]
    fn a_load_keeps_the_buffers_of_its_copies_and_nothing_of_their_bytes() {
        assert_eq!(KEPT_BYTES, 90 << 20);
        let kept = Kept::here();
        let mut host = vec![0xAAu8; 48 << 20];
        let mut card = Memory { base: BASE, bytes: vec![0; 48 << 20], largest: 0, moves: 0 };
        let mut piece = |len: usize| vec![Piece { dev: BASE, host: host.as_mut_ptr(), len }];
        let (long, short) = (piece(48 << 20), piece(5));
        PortCopier(&mut card).to_device(&long, &mut || false).unwrap();
        PortCopier(&mut card).to_host(&long, &mut || false).unwrap();
        for _ in 0..3 {
            let before = [places(&kept.to_host), places(&kept.to_device)];
            assert!(before.iter().all(|b| (1..=AT_ONCE).contains(&b.len())), "{before:?}");
            // SAFETY: no copy runs, and the piece lies in `host`, which lives to the end.
            unsafe { std::ptr::write_bytes(short[0].host, 0x55, 5) };
            card.largest = 0;
            card.bytes[..8].fill(0);
            PortCopier(&mut card).to_device(&short, &mut || false).unwrap();
            // (the buffer held 8 MiB before, and only the bytes of this copy leave it)
            assert_eq!((card.largest, &card.bytes[..8]), (5, &[0x55, 0x55, 0x55, 0x55, 0x55, 0, 0, 0][..]));
            PortCopier(&mut card).to_host(&short, &mut || false).unwrap();
            let after = [places(&kept.to_host), places(&kept.to_device)];
            assert!(before.iter().zip(&after).all(|(b, a)| b.iter().all(|x| a.contains(x))), "{before:?} {after:?}");
        }
        assert!(kept.to_host.free.lock().unwrap().iter().chain(&*kept.to_device.free.lock().unwrap()).all(Vec::is_empty));
        // the load ends
        assert!(KEPT.with(|k| k.borrow().upgrade().is_some()));
        drop(kept);
        assert!(KEPT.with(|k| k.borrow().upgrade().is_none()));
    }

    #[test]
    fn no_more_buffers_are_kept_than_a_copy_uses() {
        let b = Buffers::of(64);
        (0..3 * AT_ONCE).for_each(|_| b.give(Vec::with_capacity(64)));
        assert_eq!(places(&b).len(), AT_ONCE);
        let large = Buffers::of(64);
        large.give(Vec::with_capacity(65));
        assert!(places(&large).is_empty());
    }

    #[test]
    fn copies_join_what_lies_together_on_the_card_and_bring_back_only_their_rows() {
        let rows = layout(512);
        let fill = |seed: usize| (0..64usize << 20).map(|i| (i.wrapping_mul(31) ^ (i >> 9) ^ seed) as u8).collect::<Vec<_>>();
        let mut card = Memory { base: BASE, bytes: fill(1), largest: 0, moves: 0 };
        // the first 11 of 16 tiles, their segments in any order in host memory
        let bytes = rows.tile_bytes() as usize;
        let mut host = vec![0u8; bytes * 11];
        let mut pieces = Vec::new();
        for t in 0..11u64 {
            let at = (t as usize * 7 % 11) * bytes;
            rows.tile_pieces(t, unsafe { host.as_mut_ptr().add(at) }, &mut pieces).unwrap();
        }
        let (done, st, saved_sums) = PortCopier(&mut card).to_host(&pieces, &mut || false).unwrap();
        assert_eq!((done, st.bytes), (pieces.len(), host.len() as u64));
        // a full chunk of every head is one move with its neighbours
        assert!(card.moves <= 10 && card.largest <= WINDOW, "{} moves", card.moves);
        let saved = std::mem::replace(&mut card.bytes, fill(2));
        // the checksums are the same in another order of the pieces, with other neighbours to join
        let back: Vec<Piece> = pieces.iter().rev().copied().collect();
        let mut sums = PortCopier(&mut card).to_device(&back, &mut || false).unwrap().2;
        sums.reverse();
        assert_eq!(sums, saved_sums);
        // ... and one changed bit in the store changes the one of its piece, and no other
        let hit = pieces.len() / 2;
        unsafe { *pieces[hit].host.add(pieces[hit].len - 1) ^= 0x80 };
        let sums = PortCopier(&mut Memory { base: BASE, bytes: fill(3), largest: 0, moves: 0 }).to_device(&pieces, &mut || false).unwrap().2;
        assert!((0..pieces.len()).all(|i| (sums[i] == saved_sums[i]) == (i != hit)));
        let mut mine = vec![false; card.bytes.len()];
        for (dev, n) in (0..11).flat_map(|t| rows.tile_ranges(t).unwrap()) {
            mine[(dev - BASE) as usize..(dev - BASE + n) as usize].fill(true);
        }
        let other = fill(2);
        assert!((0..mine.len()).all(|i| card.bytes[i] == if mine[i] { saved[i] } else { other[i] }));
    }

    #[test]
    fn a_save_gives_way_between_windows_and_large_pieces_are_split() {
        let mut card = Memory { base: BASE, bytes: vec![7; 48 << 20], largest: 0, moves: 0 };
        let mut host = vec![0u8; 48 << 20];
        let mut piece = |at: usize, len: usize| Piece { dev: BASE + at as u64, host: unsafe { host.as_mut_ptr().add(at) }, len };
        let pieces = [piece(0, 20 << 20), piece(20 << 20, 28 << 20)];
        assert_eq!(PortCopier(&mut card).to_host(&pieces, &mut || true).unwrap().0, 0);
        assert_eq!(PortCopier(&mut card).to_host(&pieces, &mut || false).unwrap().0, 2);
        // (one read of the card, however many buffers it fills)
        assert_eq!((card.moves, card.largest), (1, 48 << 20));
        assert!(host.iter().all(|&b| b == 7));
        let big = |len: u64| Piece { dev: 0, host: std::ptr::null_mut(), len: len as usize };
        assert_eq!(window(&[big(WINDOW), big(1), big(1)], 0), 1);
        assert_eq!(window(&[big(WINDOW), big(1), big(1)], 1), 3);
        assert_eq!(window(&[big(2 * WINDOW), big(1)], 0), 1);
    }

    /// A copy to the card that is stopped has made the transfers before that and makes no other: the bytes it
    /// was to write behind them are the card's own, whatever happens to its host memory afterwards.
    #[test]
    fn a_copy_to_the_card_that_is_stopped_writes_nothing_more() {
        const LEN: usize = 48 << 20;
        let transfers = LEN / TRANSFER as usize;
        let mut host = vec![7u8; LEN];
        for asks in 0..=transfers {
            let mut card = Memory { base: BASE, bytes: vec![1; LEN], largest: 0, moves: 0 };
            // (the pieces lie in host memory in the opposite order)
            let half = LEN / 2;
            let pieces = [(0, half), (half, 0)].map(|(dev, at)| Piece { dev: BASE + dev as u64, host: unsafe { host.as_mut_ptr().add(at) }, len: half });
            let mut left = asks;
            let stop = &mut || {
                let none = left == 0;
                left = left.saturating_sub(1);
                none
            };
            let (whole, st, _) = PortCopier(&mut card).to_device(&pieces, stop).unwrap();
            host.fill(9);
            assert_eq!((whole, card.moves, st.bytes as usize), (asks == transfers, asks, asks * TRANSFER as usize));
            let (came, own) = card.bytes.split_at(st.bytes as usize);
            assert!(came.iter().all(|&b| b == 7) && own.iter().all(|&b| b == 1), "{asks}");
            host.fill(7);
        }
    }

    #[test]
    fn a_request_that_arrives_while_the_card_copies_is_the_next_one() {
        let (tx, rx) = std::sync::mpsc::channel();
        tx.send(1).unwrap();
        tx.send(2).unwrap();
        let seen = |r: &Receiver<i32>| {
            next_request(r, |stop| {
                assert!(stop() && stop());
                Ok(())
            })
        };
        assert_eq!(seen(&rx).unwrap(), Some(1));
        // (one that never asks)
        assert_eq!(next_request(&rx, |_| Ok(())).unwrap(), Some(2));
        assert!(next_request(&rx, |stop| if stop() { Ok(()) } else { Err("the copy failed".into()) }).is_err());
        drop(tx);
        assert_eq!(seen(&rx).unwrap(), None);
    }

    #[test]
    fn a_worker_is_told_what_the_other_engines_left() {
        let mut cmd = std::process::Command::new("true");
        let of = |cmd: &std::process::Command| cmd.get_envs().find(|(k, _)| *k == BUDGET).and_then(|(_, v)| v.map(|v| v.to_owned()));
        tell(&mut cmd, Some(&Arc::new(SharedCache::new(5 << 30, 0, false, false))), 0, 1);
        assert_eq!(of(&cmd).unwrap(), (5u64 << 30).to_string().as_str());
        // (four cards hold no more together than one)
        tell(&mut cmd, Some(&Arc::new(SharedCache::new(8 << 30, 0, false, false))), 0, 4);
        assert_eq!(of(&cmd).unwrap(), (2u64 << 30).to_string().as_str());
        tell(&mut cmd, None, 0, 1);
        assert_eq!(of(&cmd), None);
    }
}
