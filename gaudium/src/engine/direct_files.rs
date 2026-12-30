//! Prompts of a Direct engine on disk (`--prompt-store`, [`crate::prompt_store`]): what a file holds
//! of one, and how it gets there and back.
//!
//! A file holds the same bytes whatever load wrote it ([`Contents`]): the rows in groups of
//! [`Contents::group`], in each group cache after cache and head after head, then the target's state,
//! then the drafter's. So a prompt that one lane saved comes back into a load of several, with
//! another context, and the other way round.
//!
//! - **One lane** ([`Disk`]): a file comes back to the card before its prompt starts. A prompt goes to
//!   disk behind its reply, so no token waits for a write: from host memory, as with several lanes, or
//!   where that does not hold it from its kept position on the card, while no request waits
//!   ([`Disk::idle`]).
//! - **Several lanes** ([`Files`]): no lane waits for the disk. A thread writes what the lanes'
//!   prompts left in host memory ([`super::direct_host`]), and a request whose prompt a file holds
//!   waits ([`Fetch`]) until another has brought it there; then it comes to the card like any other
//!   prompt of the host memory. The lanes between them only ever wait for the store's lock, which
//!   both hold for one small copy at a time.
use crate::threads::{self, JoinHandle};
use super::direct_host::{covered, extents, named, sum_block, with_copies, HostSide, SavedRows};
use super::qwen3::host_tier::{idle_long_enough, in_pieces, range_pieces, RowSet};
use super::qwen3::prefix_cache::{shared_rows, FileStats, ImageId, PrefixCache};
use super::restore_or_read::{end_of, Drive, Offer, ReadSpeed, END};
use super::rope::{positions_id, Positions};
use crate::cache_ram::{digest128, EngineId, SavedPrompt, SharedCache};
use crate::checkpoint_id::hash_checkpoint;
use crate::prompt_store::{kernels_id, switches, Body, Card, Config, Fault, SaveAt, Store, FLAG_DIR, FLAG_SAVE};
use crate::synapse::recipe_cache::{sha256_hex, Sha256};
use crate::synapse::xfer::Piece;
use g2cf_exec::{
    arena::Span,
    runtime::dag::{DagSession, ResidentBuffer},
};
use std::{
    collections::HashSet,
    path::Path,
    sync::{
        atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering::Relaxed},
        mpsc::{channel, sync_channel, Receiver, RecvTimeoutError, SyncSender, TrySendError},
        Arc, Mutex,
    },
    time::{Duration, Instant},
};

type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;
type Guard<'a> = &'a dyn Fn() -> std::result::Result<(), String>;

/// Bytes of rows that go from the card to a file, or back, at once.
const WINDOW: u64 = 64 << 20;
/// Most bytes copied while the host memory's lock is held: about a millisecond.
const SLICE: usize = 8 << 20;

/// What a file holds of a prompt, in its order. The same for every load of a model with the same
/// formats, whatever its context, lanes and prompt tiles.
#[derive(Clone)]
pub(super) struct Contents {
    /// The append-only caches, by layer number and not by address.
    pub rows: Vec<SavedRows>,
    /// Rows of a group: whole blocks of the rows' permutation, and a part of the smallest prompt tile
    /// any load of the model keeps positions at.
    pub group: u64,
    /// The target's state behind a position, by layer number (none where the rows are all there is,
    /// whatever a load keeps in the place of one).
    pub state: Vec<Span>,
    /// The state a drafter adds.
    pub drafter: Vec<Span>,
}

fn bytes(spans: &[Span]) -> u64 {
    spans.iter().map(|s| s.bytes()).sum()
}

/// Sizes of a state's parts, for a key.
fn sizes(spans: &[Span]) -> String {
    let mut h = Sha256::new();
    spans.iter().for_each(|s| h.update_u64(s.bytes()));
    format!("{} parts of {} bytes ({})", spans.len(), bytes(spans), &h.finalize_hex()[..8])
}

impl Contents {
    /// The caches in groups.
    fn grouped(&self) -> std::result::Result<RowSet, String> {
        RowSet::new(self.rows.iter().map(|p| p.layout(self.group)).collect::<std::result::Result<_, _>>()?)
    }

    /// Groups of a file of `rows` rows.
    // TODO(rusty-bends-overhaul): they hold every row below `rows`.
    fn groups(&self, rows: u64) -> u64 {
        rows.div_ceil(self.group)
    }

    /// Where a file of `rows` rows lies on the card; `grouped`: [`Self::grouped`].
    fn parts<'a>(&self, grouped: &'a RowSet, rows: u64) -> Parts<'a> {
        let state = self.state.iter().chain(&self.drafter).map(|s| (s.address(), s.bytes())).collect();
        Parts { rows: grouped, groups: self.groups(rows), state }
    }

    /// Bytes of a file of `rows` rows.
    fn body(&self, rows: u64) -> Body {
        let group: u64 = self.rows.iter().map(|p| p.caches.len() as u64 * p.heads * p.row_bytes * self.group).sum();
        [self.groups(rows) * group + bytes(&self.state), bytes(&self.drafter)]
    }

    /// Whether lanes with the host rows `rows` fill files of these: a tile of theirs holds whole groups, and
    /// the same runs of rows. `every`: the rows between positions that every load goes on from.
    fn check_rows(&self, rows: &RowSet, every: u64) -> std::result::Result<(), String> {
        let of_file: Vec<usize> = self.rows.iter().flat_map(|p| std::iter::repeat_n(p.row_bytes as usize, p.caches.len() * p.heads as usize)).collect();
        if !rows.tile().is_multiple_of(self.group) || !every.is_multiple_of(self.group) || rows.runs() != of_file {
            return Err(format!("{FLAG_DIR}: the lanes' rows, {} a tile, do not fill files of {} rows a group", rows.tile(), self.group));
        }
        Ok(())
    }

    /// Whether `state`, the parts of a lane's state in host memory, is that of a file, the target's part and
    /// the drafter's behind it. (A file without either says nothing of what a lane keeps in their place.)
    // TODO(rusty-bends-overhaul): the two are then the same bytes in the same order, so a drafter's part is
    // never taken for the target's.
    fn check_state(&self, state: &[(u64, u64)]) -> std::result::Result<(), String> {
        let of_file: Vec<(u64, u64)> = self.state.iter().chain(&self.drafter).map(|s| (s.address(), s.bytes())).collect();
        if !of_file.is_empty() && !in_pieces(&of_file).iter().map(|s| s.1).eq(state.iter().map(|s| s.1)) {
            return Err(format!("{FLAG_DIR}: a lane's state is not the one of a file"));
        }
        Ok(())
    }

    /// [`Files::open`]'s checks of a lane with the kept prompts `lane`, in host tiles of `tile` rows.
    #[cfg(test)]
    pub(super) fn check_lane(&self, lane: &super::direct_host::LaneRows, tile: u64, every: u64) -> std::result::Result<(), String> {
        let l = lane.layout(tile)?;
        self.check_rows(&l.rows, every)?;
        l.slots.iter().try_for_each(|s| self.check_state(&in_pieces(s)))
    }

    /// The layout of the files, for the key of a store.
    pub(super) fn layout(&self) -> String {
        let part = |p: &SavedRows| format!("{} caches of {} heads of {} bytes in blocks of {} rows", p.caches.len(), p.heads, p.row_bytes, p.block);
        let rows: Vec<String> = self.rows.iter().map(part).collect();
        format!("groups of {} rows of {}; state: {}", self.group, rows.join(" and "), sizes(&self.state))
    }

    /// What decides the drafter's part of a file, for [`Store::with_drafter`]: its checkpoint, how
    /// `format` says its weights are stored, and its layout. Empty: it adds nothing.
    pub(super) fn drafter(&self, checkpoint: Option<&Path>, format: &str) -> Result<String> {
        let Some(dir) = checkpoint.filter(|_| !self.drafter.is_empty()) else { return Ok(String::new()) };
        Ok(format!("{} ({format}), state: {}", fingerprint(dir, false)?, sizes(&self.drafter)))
    }
}

/// What a checkpoint is, for a key: every file its weights may come from and when that was last
/// written ([`hash_checkpoint`]), and a target's tokenizer (`target`; a drafter has none).
// TODO(rusty-bends-overhaul): weights written after a prompt was saved never meet its rows: their
// file time is in the key.
pub(super) fn fingerprint(dir: &Path, target: bool) -> Result<String> {
    let digest = || {
        let mut h = Sha256::new();
        h.update_str("Direct checkpoint 2");
        hash_checkpoint(&mut h, dir)?;
        for name in if target { crate::dfusion::tokenizer_files(dir)? } else { vec![] } {
            h.update_str(&name);
            let text = std::fs::read(dir.join(&name))?;
            h.update_u64(text.len() as u64);
            h.update(&text);
        }
        Ok::<_, std::io::Error>(h.finalize_hex())
    };
    Ok(digest().map_err(|e| format!("{FLAG_DIR}: {}: {e}", dir.display()))?)
}

/// The part of a store's key every engine states: the format of its state (`engine`: raise its
/// number when the order or meaning of the bytes changes), this version, the kernel files, the
/// switches that start with one of `prefixes`, and the checkpoint.
pub(super) fn identity(engine: &str, kernels: &Path, prefixes: &[&str], target: &Path) -> Result<Vec<(&'static str, String)>> {
    Ok(vec![
        ("engine", engine.into()),
        ("gaudium", env!("CARGO_PKG_VERSION").into()),
        ("kernels", kernels_id(kernels).map_err(|e| format!("{FLAG_DIR}: {e}"))?),
        ("switches", switches(prefixes)),
        ("target", fingerprint(target, true)?),
    ])
}

/// The weight format of a load of `cfg`, for the key of a store: FP8 weights round as their
/// activation table says.
pub(super) fn weights(cfg: &super::EngineConfig, fp8: bool) -> String {
    if !fp8 {
        return "BF16".into();
    }
    let table = std::fs::read(super::fp8_pack::act_path_of(cfg));
    format!("FP8, activation table {}", table.map_or("none".into(), |b| sha256_hex(&b)[..16].to_string()))
}

/// The bytes of a file in parts that move as one.
trait Windows {
    fn bytes(&self, i: usize) -> usize;
    /// Part `i` into `out`, which has its size.
    fn load(&mut self, i: usize, out: &mut [u8]) -> std::result::Result<(), String>;
    /// Part `i` out of `data`, which is all of it.
    fn store(&mut self, i: usize, data: &[u8]) -> std::result::Result<(), String>;
}

/// Parts as the store reads and writes them: one run of bytes.
struct Stream<W> {
    parts: W,
    next: usize,
    buf: Vec<u8>,
    at: usize,
}

impl<W> Stream<W> {
    fn new(parts: W) -> Self {
        Self { parts, next: 0, buf: Vec::new(), at: 0 }
    }
}

// TODO(rusty-bends-overhaul): every byte of the parts passes once, in order, and a part is stored
// only when all of it has come.
impl<W: Windows> Card for Stream<W> {
    fn read(&mut self, bytes: usize) -> std::result::Result<Vec<u8>, String> {
        let mut out = Vec::with_capacity(bytes);
        while out.len() < bytes {
            if self.at == self.buf.len() {
                self.buf.resize(self.parts.bytes(self.next), 0);
                self.parts.load(self.next, &mut self.buf)?;
                (self.next, self.at) = (self.next + 1, 0);
            }
            let n = (bytes - out.len()).min(self.buf.len() - self.at);
            out.extend_from_slice(&self.buf[self.at..self.at + n]);
            self.at += n;
        }
        Ok(out)
    }

    fn write(&mut self, mut data: &[u8]) -> std::result::Result<(), String> {
        while !data.is_empty() {
            let all = self.parts.bytes(self.next);
            let (now, rest) = data.split_at((all - self.buf.len()).min(data.len()));
            self.buf.extend_from_slice(now);
            data = rest;
            if self.buf.len() == all {
                self.parts.store(self.next, &self.buf)?;
                self.buf.clear();
                self.next += 1;
            }
        }
        Ok(())
    }
}

/// Where the parts of a file lie on the card: windows of groups, then the state.
struct Parts<'a> {
    rows: &'a RowSet,
    groups: u64,
    /// Device ranges of the state, the drafter's last.
    state: Vec<(u64, u64)>,
}

impl Parts<'_> {
    fn per_window(&self) -> u64 {
        (WINDOW / self.rows.tile_bytes()).max(1)
    }

    /// The windows of rows and the state behind them.
    fn count(&self) -> usize {
        self.groups.div_ceil(self.per_window()) as usize + usize::from(!self.state.is_empty())
    }

    fn of(&self, i: usize) -> std::ops::Range<u64> {
        let from = i as u64 * self.per_window();
        from.min(self.groups)..(from + self.per_window()).min(self.groups)
    }

    /// Where part `i` lies on the card, for a copy of it at `host`: the state behind the last rows.
    fn pieces(&self, i: usize, host: *mut u8) -> std::result::Result<Vec<Piece>, String> {
        let groups = self.of(i);
        if groups.is_empty() {
            return range_pieces(&self.state, host, self.bytes(i) as u64);
        }
        let mut out = Vec::new();
        for (n, g) in groups.enumerate() {
            // SAFETY: `host` has the bytes of the part, which are those of its groups.
            self.rows.tile_pieces(g, unsafe { host.add(n * self.rows.tile_bytes() as usize) }, &mut out)?;
        }
        Ok(out)
    }

    fn bytes(&self, i: usize) -> usize {
        let groups = self.of(i);
        let n = if groups.is_empty() { self.state.iter().map(|r| r.1).sum() } else { (groups.end - groups.start) * self.rows.tile_bytes() };
        n as usize
    }
}

/// The rows and the state of one lane on the card.
struct OnCard<'a> {
    session: &'a mut DagSession,
    areas: &'a [ResidentBuffer],
    guard: Guard<'a>,
    parts: Parts<'a>,
}

impl Windows for OnCard<'_> {
    fn bytes(&self, i: usize) -> usize {
        self.parts.bytes(i)
    }

    fn load(&mut self, i: usize, out: &mut [u8]) -> std::result::Result<(), String> {
        let pieces = self.parts.pieces(i, out.as_mut_ptr())?;
        with_copies(self.session, self.areas, self.guard, &mut |copier| {
            let (done, ..) = copier.to_host(&pieces, &mut || false)?;
            if done == pieces.len() { Ok(()) } else { Err("a copy from the card ended early".into()) }
        })
        .map_err(|e| e.to_string())
    }

    fn store(&mut self, i: usize, data: &[u8]) -> std::result::Result<(), String> {
        // (a copy to the card only reads its host side)
        let pieces = self.parts.pieces(i, data.as_ptr().cast_mut())?;
        with_copies(self.session, self.areas, self.guard, &mut |copier| Ok(copier.to_device(&pieces, &mut || false).map(|_| ())?)).map_err(|e| e.to_string())
    }
}

/// The row a prompt of `len` tokens is saved at, in tiles of `tile` rows (`None`: it has none).
// TODO(rusty-bends-overhaul): the row is a whole number of tiles, above 0 and below the last
// token of the prompt.
pub(super) fn save_row(at: SaveAt, len: u64, tile: u64) -> Option<u64> {
    let last = crate::verified::pc_anchor_tiles(len, tile) * tile;
    let row = match at {
        SaveAt::Last => last,
        // (a prompt that ends before the row is not saved)
        SaveAt::Row(n) if len > n => n / tile * tile,
        SaveAt::Row(_) => return None,
    };
    (row > 0 && row <= last).then_some(row)
}

/// Prompts by [`name`].
type Settled = Arc<Mutex<HashSet<[u64; 2]>>>;

/// What the saves of a load came to.
#[derive(Default)]
struct Tally {
    saved: AtomicU64,
    bytes: AtomicU64,
    skipped: AtomicU64,
}

impl Tally {
    fn wrote(&self, body: Body) {
        self.saved.fetch_add(1, Relaxed);
        self.bytes.fetch_add(body.iter().sum(), Relaxed);
    }

    /// A prompt of `rows` rows that was to be saved is not.
    fn skip(&self, rows: u64, why: &str) {
        self.skipped.fetch_add(1, Relaxed);
        crate::log_behind!("[gaudium] saved prompts: a prompt of {rows} rows is not saved: {why}");
    }

    fn stats(&self) -> FileStats {
        FileStats { saved: self.saved.load(Relaxed), saved_bytes: self.bytes.load(Relaxed), skipped: self.skipped.load(Relaxed) }
    }
}

/// Parts another thread sends, as the store reads them.
struct Piped {
    parts: Receiver<Vec<u8>>,
    buf: Vec<u8>,
    at: usize,
}

impl Card for Piped {
    // TODO(rusty-bends-overhaul): every byte sent passes once and in order, and a file whose sender left
    // before its last byte is never finished.
    fn read(&mut self, bytes: usize) -> std::result::Result<Vec<u8>, String> {
        let mut out = Vec::with_capacity(bytes);
        while out.len() < bytes {
            if self.at == self.buf.len() {
                (self.buf, self.at) = (crate::threads::recv(&self.parts).map_err(|_| "a request needed the card")?, 0);
            }
            let n = (bytes - out.len()).min(self.buf.len() - self.at);
            out.extend_from_slice(&self.buf[self.at..self.at + n]);
            self.at += n;
        }
        Ok(out)
    }

    fn write(&mut self, _: &[u8]) -> std::result::Result<(), String> {
        Err("nothing is restored this way".into())
    }
}

/// How passing a prompt on to its writer ended.
#[derive(Debug, PartialEq, Eq)]
enum Passed {
    All,
    /// A request waits for the card.
    GaveWay,
    /// The writer has given up.
    Refused,
    /// The drive has taken no part for as long as it may.
    Hung,
}

/// Passes the first `parts` parts of `from` to `to`, until `stop` says that a request waits, or no part has
/// been taken for `most`. Without `most` the drive may take as long as it likes: this only ever waits between
/// two tests of `stop`.
// TODO(rusty-bends-overhaul): a part is copied only after `stop` said no, and at most one part after the
// last such answer; with `most`, no wait for the writer is longer.
fn pass_on(from: &mut impl Windows, parts: usize, to: &SyncSender<Vec<u8>>, most: Option<Duration>, stop: &mut dyn FnMut() -> bool,
    #[cfg(test)] time: Option<&crate::prompt_store::TestTime>,
) -> std::result::Result<Passed, String> {
    #[cfg(test)]
    let now = || time.map_or_else(Instant::now, crate::prompt_store::TestTime::now);
    #[cfg(not(test))]
    let now = Instant::now;
    for i in 0..parts {
        if stop() {
            return Ok(Passed::GaveWay);
        }
        let mut part = vec![0; from.bytes(i)];
        from.load(i, &mut part)?;
        let began = now();
        loop {
            match to.try_send(part) {
                Ok(()) => break,
                Err(TrySendError::Disconnected(_)) => return Ok(Passed::Refused),
                Err(TrySendError::Full(back)) => part = back,
            }
            if stop() {
                return Ok(Passed::GaveWay);
            }
            if most.is_some_and(|most| now().duration_since(began) >= most) {
                return Ok(Passed::Hung);
            }
            let delay = Duration::from_millis(1);
            #[cfg(test)]
            if let Some(time) = time {
                time.sleep(delay);
                continue;
            }
            std::thread::sleep(delay);
        }
    }
    Ok(Passed::All)
}

/// A kept prompt on its way to disk.
struct Held {
    form: usize,
    #[cfg(test)]
    tiles: u64,
    rows: u64,
    /// The slot of its state.
    slot: usize,
    /// The token ids of the file.
    ids: Vec<i32>,
}

/// The prompt `table` holds, at the kept position that goes to disk; `group`: the rows of a group of the
/// file, which another load's positions may be apart.
// TODO(rusty-bends-overhaul): its state is one the table lets a request resume from, and its ids are
// those of the rows below it and one more.
fn held(table: &PrefixCache, stores: &[Store], group: u64) -> Option<Held> {
    let (tokens, images, slots) = table.asked();
    let form = form(images, stores.len())?;
    let tile = table.tile();
    let states: Vec<u64> = slots.iter().map(|s| s.0).collect();
    let tiles = save_tiles(stores[form].save_at()?, &states, tokens.len() as u64, tile, group.max(tile))?;
    let slot = slots.iter().find(|s| s.0 == tiles)?.1;
    let rows = tiles * tile;
    Some(Held { form, #[cfg(test)] tiles, rows, slot, ids: tokens.get(..rows as usize + 1)?.to_vec() })
}

/// Where the spans `parts` of a live state `live` lie in a copy of it, one span after another, as
/// `(offset, bytes)`.
// TODO(rusty-bends-overhaul): each part lies whole in one span of the state.
fn places(live: &[Span], parts: &[Span]) -> Result<Vec<(u64, u64)>> {
    let of = |part: &Span| {
        let mut at = 0;
        for s in live {
            if s.contains(*part) {
                return Ok((at + part.address() - s.address(), part.bytes()));
            }
            at += s.bytes();
        }
        Err(format!("{FLAG_DIR}: a part of a file at {:#x} is in no kept position", part.address()).into())
    };
    parts.iter().map(of).collect()
}

/// What a load of one lane still has to write from the card, and the thread that writes it.
struct Saver {
    /// The files, a store for each form of positions.
    drive: Drive,
    /// Whether prompts are saved, and whether the program ends behind its replies.
    saves: bool,
    ends: bool,
    done: Settled,
    writer: Option<JoinHandle<()>>,
    /// Longest wait for the writer where no request can end it.
    most: Duration,
    tally: Arc<Tally>,
}

impl Saver {
    fn new(cfg: &Config, stores: Vec<Store>) -> Self {
        Self { drive: Drive::new(stores), saves: cfg.save.is_some(), ends: cfg.ends, done: Arc::default(), writer: None, most: END, tally: Arc::default() }
    }

    fn settled(&self, held: &Held) -> bool {
        self.done.lock().unwrap_or_else(|e| e.into_inner()).contains(&name(held.form, &held.ids))
    }

    /// A thread has all of the last prompt and is still writing it.
    fn busy(&self) -> bool {
        self.writer.as_ref().is_some_and(|w| !w.is_finished())
    }

    /// Whether the last file is finished, waiting for it until `stop`.
    fn finished(&mut self, stop: &mut dyn FnMut() -> bool) -> bool {
        while self.busy() {
            if stop() {
                return false;
            }
            std::thread::sleep(Duration::from_millis(2));
        }
        if let Some(writer) = self.writer.take() {
            let _ = threads::wait(writer);
        }
        true
    }

    /// Writes `held` from the first `parts` parts of `from`, on a thread of its own, and gives way once
    /// `stop` says that a request waits. It is not written when it is there already or has no room, which
    /// settles it. Only that thread asks the drive, which may hang: a program that ends behind its reply has
    /// no request to give way to, and gives the file up once the drive has taken nothing of it for `most`.
    // TODO(rusty-bends-overhaul): the parts are read only before this returns, and a file that lacks one
    // of them never gets its name.
    fn write(&mut self, held: Held, body: Body, from: &mut impl Windows, parts: usize, stop: &mut dyn FnMut() -> bool) -> Result<Passed> {
        let (tx, rx) = sync_channel(1);
        let (rows, key) = (held.rows, name(held.form, &held.ids));
        let (drive, done, tally) = (self.drive.clone(), Arc::clone(&self.done), Arc::clone(&self.tally));
        let builder = std::thread::Builder::new().name("prompt-write".into());
        let writer = threads::spawn_on(builder, move || {
            let (t0, Held { form, rows, ids, .. }) = (Instant::now(), held);
            let settle = || done.lock().unwrap_or_else(|e| e.into_inner()).insert(name(form, &ids));
            let store = &drive.stores[form];
            let written = match store.room(&ids, body) {
                Ok(true) => store.write(&ids, body, &mut Piped { parts: rx, buf: Vec::new(), at: 0 }),
                Ok(false) => {
                    settle();
                    return;
                }
                Err(why) => Err(Fault::File(why)),
            };
            match written {
                Ok(path) => {
                    drive.keep_speeds();
                    settle();
                    tally.wrote(body);
                    crate::log_behind!("[gaudium] saved prompts: {}", moved("saved", rows, body, t0, &path));
                }
                Err(Fault::File(why) | Fault::Slow(why)) => {
                    settle();
                    tally.skip(rows, &why);
                }
                // (it gave way: the card's prompt is looked at again when nothing waits)
                Err(Fault::Card(_)) => {}
            }
        })?;
        let passed = pass_on(
            from, parts, &tx, self.ends.then_some(self.most), stop,
            #[cfg(test)]
            self.test_time(),
        );
        drop(tx);
        if passed == Ok(Passed::Hung) {
            // (the thread is left alone: it holds copies only, and its file never gets its name)
            self.done.lock().unwrap_or_else(|e| e.into_inner()).insert(key);
            self.tally.skip(rows, &format!("the drive has taken nothing of it for {:.0} s", self.most.as_secs_f64()));
            return Ok(Passed::Hung);
        }
        self.writer = Some(writer);
        if self.ends {
            self.end();
        }
        Ok(passed?)
    }
}

impl Saver {
    #[cfg(test)]
    fn test_time(&self) -> Option<&crate::prompt_store::TestTime> {
        self.drive.stores.first()?.time.as_deref()
    }

    /// The writer, which has all its parts, finishes its file, unless the drive hangs.
    fn end(&mut self) {
        let Some(writer) = self.writer.take() else { return };
        #[cfg(test)]
        let ended = if let Some(time) = self.test_time() {
            super::restore_or_read::end_of_with_clock(writer, self.most, || time.now(), |nap| time.sleep(nap))
        } else {
            end_of(writer, self.most)
        };
        #[cfg(not(test))]
        let ended = end_of(writer, self.most);
        if !ended {
            self.tally.skipped.fetch_add(1, Relaxed);
        }
    }
}

impl Drop for Saver {
    /// A file that has all its parts is finished.
    fn drop(&mut self) {
        self.end();
    }
}

/// Prompts of an engine of one lane kept on disk: the state of a kept position and the rows below it,
/// moved through the session's staging buffer.
pub(super) struct Disk {
    /// The allocations the state and its kept copies lie in.
    areas: Vec<ResidentBuffer>,
    contents: Contents,
    rows: RowSet,
    /// The parts of a file's state in each kept position.
    slots: Vec<Vec<(u64, u64)>>,
    /// Writes the prompts that host memory holds, and those it does not.
    files: Option<Files>,
    saver: Saver,
}

impl Disk {
    /// The caches and the state of `contents` lie in `areas`.
    pub(super) fn new(cfg: &Config, stores: Vec<Store>, areas: Vec<ResidentBuffer>, contents: Contents) -> Result<Self> {
        let rows = contents.grouped()?;
        let caches = named("saved rows of layer cache", contents.rows.iter().flat_map(|p| &p.caches));
        let states = named("saved state", &contents.state).chain(named("saved state of the drafter", &contents.drafter));
        covered(&extents(&areas), caches.chain(states))?;
        Ok(Self { areas, contents, rows, slots: Vec::new(), files: None, saver: Saver::new(cfg, stores) })
    }

    /// The kept positions are copies of `live` at `kept`, in `pool` where that is an allocation of their
    /// own; `host`: the host memory behind them.
    pub(super) fn with_slots(mut self, live: &[Span], kept: &[Span], pool: Option<ResidentBuffer>, host: Option<&HostSide>) -> Result<Self> {
        let parts: Vec<Span> = self.contents.state.iter().chain(&self.contents.drafter).copied().collect();
        let places = places(live, &parts)?;
        self.slots = kept.iter().map(|s| places.iter().map(|p| (s.address() + p.0, p.1)).collect()).collect();
        self.areas.extend(pool);
        let slots = self.slots.iter().enumerate();
        let parts = slots.flat_map(|(k, s)| s.iter().enumerate().map(move |(i, r)| (format!("part {i} of kept position {k}"), r.0, r.1)));
        covered(&extents(&self.areas), parts)?;
        let own = &self.saver;
        // (a program that ends with its reply has no time for a detour)
        if let Some(host) = host.filter(|_| own.saves && !own.ends) {
            let (cache, id, rows, state) = host.shelf();
            let settled = (Arc::clone(&own.tally), Arc::clone(&own.done));
            match Shelf::new(own.drive.clone(), Arc::clone(cache), id, rows, state, self.contents.clone(), rows.tile(), Some(places), settled) {
                Ok(shelf) => self.files = Some(Files::run(Arc::new(shelf), true)?),
                Err(why) => eprintln!("[gaudium] saved prompts: written from the card and not from host memory ({why})"),
            }
        }
        Ok(self)
    }

    /// The row prompts are asked to be saved at (`None`: at their last position, or not at all).
    pub(super) fn row_asked(&self) -> Option<u64> {
        match self.saver.drive.stores.first()?.save_at()? {
            // (where every load can go on from)
            SaveAt::Row(n) => Some(n / self.contents.group * self.contents.group),
            SaveAt::Last => None,
        }
    }

    /// The row a prompt of `len` tokens is saved at, in tiles of `tile` rows, if it is saved.
    pub(super) fn saves_at(&self, len: u64, tile: u64) -> Option<u64> {
        save_row(self.saver.drive.stores.first()?.save_at()?, len, tile.max(self.contents.group))
    }

    /// Whether a prompt with these marks can be on disk.
    pub(super) fn takes(&self, marks: &[ImageId]) -> bool {
        form(marks, self.saver.drive.stores.len()).is_some()
    }

    pub(super) fn stats(&self) -> Option<FileStats> {
        self.saver.saves.then(|| self.saver.tally.stats())
    }

    /// Whether host memory holds the prompt, for the thread that writes from there.
    fn in_host(&self, held: &Held, images: &[ImageId]) -> bool {
        self.files.as_ref().is_some_and(|f| f.shelf.holds(&held.ids, images, held.rows))
    }

    /// The prompt on the card that a request with `prompt` would write over before it is on disk.
    // TODO(rusty-bends-overhaul): a prompt the new one goes on from is not lost: a file of the new one
    // serves every request the old one's would.
    pub(super) fn leaving(&self, table: &PrefixCache, prompt: &[i32], images: &[ImageId]) -> Option<Leaving> {
        let held = held(table, &self.saver.drive.stores, self.contents.group).filter(|_| self.saver.saves)?;
        let marks = table.held().1.to_vec();
        let goes_on = shared_rows(prompt, images, &held.ids, &marks).1 >= held.rows;
        (!goes_on && !self.saver.busy() && !self.saver.settled(&held)).then_some(Leaving { held, marks })
    }

    /// The request that `leaving` was asked for has planned: host memory may have taken that prompt.
    pub(super) fn left(&self, leaving: Option<Leaving>) {
        if let Some(l) = leaving.filter(|l| !self.in_host(&l.held, &l.marks)) {
            self.saver.tally.skip(l.held.rows, "the next request came first");
        }
    }

    /// While no request waits: writes the prompt on the card to disk where host memory does not hold it.
    /// Gives way once `stop` says that a request waits; the file begins again at the next call.
    pub(super) fn idle(&mut self, session: &mut DagSession, table: &PrefixCache, stop: &mut dyn FnMut() -> bool, guard: Guard) -> Result<()> {
        self.saver.drive.keep_speeds_aside();
        if !self.saver.saves {
            return Ok(());
        }
        // (a program that ends with its reply has no request to give way to)
        let mut never = || false;
        let stop = if self.saver.ends { &mut never } else { stop };
        if !self.saver.finished(stop) {
            return Ok(());
        }
        let Some(held) = held(table, &self.saver.drive.stores, self.contents.group) else { return Ok(()) };
        let body = self.contents.body(held.rows);
        if self.in_host(&held, table.held().1) || self.saver.settled(&held) || !self.saver.ends && !idle_long_enough(stop) {
            return Ok(());
        }
        let state = self.slots.get(held.slot).ok_or("a kept position without its slot")?.clone();
        let parts = Parts { rows: &self.rows, groups: self.contents.groups(held.rows), state };
        let count = parts.count();
        self.saver.write(held, body, &mut OnCard { session, areas: &self.areas, guard, parts }, count, stop)?;
        Ok(())
    }

    /// The longest file of a prompt that `prompt` starts like, past `above` rows, when bringing it back is
    /// faster than reading those rows. Nothing on the card has changed yet.
    pub(super) fn offer(&self, prompt: &[i32], marks: &[ImageId], above: u64, tile: u64) -> Option<Offer> {
        let drive = &self.saver.drive;
        let file = drive.look(form(marks, drive.stores.len())?, prompt, above, tile, &|| false)?;
        // (a longer context may have saved more rows than these caches hold)
        let body = (self.contents.groups(file.rows) <= self.rows.tiles()).then(|| self.contents.body(file.rows))?;
        drive.offer(file, body, &|| false)
    }

    /// Copies `file` to the live state and the rows below it. It gives up ([`Fault::Slow`]) once reading the
    /// rows that the card has not is faster than the rest of it.
    pub(super) fn restore(&self, session: &mut DagSession, file: Offer, guard: Guard) -> std::result::Result<String, Fault> {
        let (t0, rows) = (Instant::now(), file.rows);
        let body = self.contents.body(rows);
        let parts = self.contents.parts(&self.rows, rows);
        let reading = file.read;
        let read = file.copy(&mut Stream::new(OnCard { session, areas: &self.areas, guard, parts }), &|| false);
        if matches!(read, Err(Fault::File(_))) {
            // (a damaged file is deleted, and its prompt may be saved again)
            self.saver.done.lock().unwrap_or_else(|e| e.into_inner()).clear();
        }
        Ok(format!("{}; reading them takes about {:.1} s", moved("restored", rows, body, t0, &read?), reading.as_secs_f64()))
    }

    /// The request's prompt had the rows `from..to` read in `took`.
    pub(super) fn read(&self, from: u64, to: u64, took: Duration) {
        self.saver.drive.speed.note(from, to, took);
    }
}

/// A prompt that is about to leave the card, and its marks.
pub(super) struct Leaving {
    held: Held,
    marks: Vec<ImageId>,
}

fn moved(what: &str, rows: u64, body: Body, t0: Instant, path: &Path) -> String {
    let (gib, s) = (body.iter().sum::<u64>() as f64 / (1u64 << 30) as f64, t0.elapsed().as_secs_f64());
    format!("{what} {rows} rows ({gib:.2} GiB in {s:.1} s, {:.2} GiB/s) {} {}", gib / s, if what == "saved" { "to" } else { "from" }, path.display())
}

/// Says that the rows a file brought were read by another build.
pub(super) fn warn_other_build() {
    crate::log_behind!("[gaudium] saved prompts: ANOTHER BUILD of this program read that prompt: this run says nothing about how this build reads prompts");
}

/// How the segment of a tile in host memory and a file order the same rows.
#[derive(Clone, Debug)]
struct Order {
    /// Bytes of a row of each run of the segment (one cache's rows of one head).
    runs: Vec<usize>,
    group: usize,
    groups: usize,
}

impl Order {
    /// Calls `each(in the file, in the segment, bytes)` for the runs of every group of a tile.
    // TODO(rusty-bends-overhaul): the ranges cover the bytes of a tile once on both sides.
    fn walk(&self, mut each: impl FnMut(usize, usize, usize)) {
        let (mut file, rows) = (0, self.group * self.groups);
        for g in 0..self.groups {
            let mut run = 0;
            for row in &self.runs {
                let n = row * self.group;
                each(file, run + g * n, n);
                file += n;
                run += row * rows;
            }
        }
    }
}

/// The prompts on disk of a load with host memory behind its lanes.
struct Shelf {
    drive: Drive,
    cache: Arc<SharedCache>,
    id: EngineId,
    /// Rows of a tile of the host memory, its bytes and those of its pieces.
    tile: u64,
    tile_bytes: usize,
    pieces: Vec<usize>,
    order: Order,
    /// Bytes of the parts of a state.
    state: Vec<usize>,
    /// Where in a state the parts of a file's lie, as `(offset, bytes)`, in the file's order.
    places: Vec<(usize, usize)>,
    contents: Contents,
    /// Rows between the positions that every load of the model can go on from.
    every: u64,
    max_rows: u64,
    tally: Arc<Tally>,
    /// The prompts that are settled: on disk, on their way there, or never to be.
    done: Settled,
    /// The model is being unloaded.
    stop: AtomicBool,
    /// Requests that wait for a file: a save lets them have the disk.
    fetching: AtomicUsize,
    /// One file comes in at a time, so that two requests with one prompt bring it once.
    incoming: Mutex<()>,
}

/// Which store holds rows of a prompt with these marks (`None`: they are not kept on disk).
// TODO(rusty-bends-overhaul): a prompt with pictures is never saved: a file names tokens alone.
fn form(marks: &[ImageId], stores: usize) -> Option<usize> {
    let form = match marks {
        [] => 0,
        [one] if positions_id(Positions::Long) == Some(*one) => 1,
        _ => return None,
    };
    (form < stores).then_some(form)
}

/// Of the kept positions `states` (whole tiles) of a prompt of `len` tokens, the one that goes to
/// disk: the last, or one a little before it that every load of the model can go on from.
// TODO(rusty-bends-overhaul): it is one of `states`, below the prompt's last token and no later than
// the row asked for.
fn save_tiles(at: SaveAt, states: &[u64], len: u64, tile: u64, every: u64) -> Option<u64> {
    let most = match at {
        SaveAt::Last => u64::MAX,
        // (a prompt that ends before the row is not saved)
        SaveAt::Row(n) if len > n => n,
        SaveAt::Row(_) => return None,
    };
    let can = || states.iter().copied().filter(|k| *k > 0 && k * tile < len && k * tile <= most);
    let last = can().max()?;
    let common = can().filter(|k| (k * tile).is_multiple_of(every) && (last - k) * tile < every).max();
    Some(common.unwrap_or(last))
}

/// A prompt in host memory on its way to a file, or one from a file on its way there.
struct InMemory<'a> {
    shelf: &'a Shelf,
    entry: u64,
    ids: &'a [i32],
    marks: &'a [ImageId],
    tiles: u64,
    /// The one who waits has gone.
    cancel: Option<&'a AtomicBool>,
    segment: Vec<u8>,
}

impl InMemory<'_> {
    fn check(&self) -> std::result::Result<(), String> {
        if self.shelf.stop.load(Relaxed) {
            return Err("the model is being unloaded".into());
        }
        if self.cancel.is_some_and(|c| c.load(Relaxed)) {
            return Err("its request was cancelled".into());
        }
        // (a save gives the disk to the requests that wait for it)
        while self.cancel.is_none() && self.shelf.fetching.load(Relaxed) > 0 && !self.shelf.stop.load(Relaxed) {
            std::thread::sleep(Duration::from_millis(5));
        }
        Ok(())
    }

    fn tile(&self, i: usize) -> Option<u64> {
        (i < self.tiles as usize).then_some(i as u64)
    }
}

impl Windows for InMemory<'_> {
    fn bytes(&self, i: usize) -> usize {
        self.tile(i).map_or_else(|| self.shelf.places.iter().map(|p| p.1).sum(), |_| self.shelf.tile_bytes)
    }

    // TODO(rusty-bends-overhaul): no byte goes to a file before the checksum of its block held.
    fn load(&mut self, i: usize, out: &mut [u8]) -> std::result::Result<(), String> {
        self.check()?;
        let (block, shelf) = (self.tile(i), self.shelf);
        self.segment.resize(block.map_or_else(|| shelf.state.iter().sum(), |_| out.len()), 0);
        let mut sum = None;
        for (n, part) in self.segment.chunks_mut(SLICE).enumerate() {
            let store = shelf.cache.inner.lock().unwrap_or_else(|e| e.into_inner());
            sum = store.copy_out(self.entry, self.ids, self.marks, self.tiles, block, n * SLICE, part)?;
        }
        let pieces = if block.is_some() { &shelf.pieces } else { &shelf.state };
        if sum.is_some() && sum != sum_block(&self.segment, pieces) {
            let mut store = shelf.cache.inner.lock().unwrap_or_else(|e| e.into_inner());
            store.fail(self.entry);
            store.settle();
            return Err("its copy in host memory changed since it was made (checksum); that copy is dropped".into());
        }
        match block {
            Some(_) => {
                shelf.order.walk(|file, at, n| out[file..file + n].copy_from_slice(&self.segment[at..at + n]));
                0
            }
            None => shelf.places.iter().fold(0, |file, &(at, n)| {
                out[file..file + n].copy_from_slice(&self.segment[at..at + n]);
                file + n
            }),
        };
        Ok(())
    }

    fn store(&mut self, i: usize, data: &[u8]) -> std::result::Result<(), String> {
        self.check()?;
        let (block, shelf) = (self.tile(i), self.shelf);
        let lock = || shelf.cache.inner.lock().unwrap_or_else(|e| e.into_inner());
        let bytes = block.map_or_else(|| shelf.state.iter().sum(), |_| data.len());
        let mut to = lock().take_block(self.entry, bytes as u64).ok_or("host memory has no room for it any more")?;
        let segment = to.as_mut_slice();
        match block {
            Some(_) => shelf.order.walk(|file, at, n| segment[at..at + n].copy_from_slice(&data[file..file + n])),
            // (only lanes whose state is a file's bring one here)
            None => segment.copy_from_slice(data),
        }
        let pieces = if block.is_some() { &shelf.pieces } else { &shelf.state };
        let sum = sum_block(segment, pieces).ok_or("a block without bytes")?;
        if !lock().put_block(self.entry, block.unwrap_or(self.tiles), block.is_none(), to, sum) {
            return Err("host memory gave its place to another prompt".into());
        }
        Ok(())
    }
}

impl Shelf {
    /// Whether host memory holds the prompt `ids`, but for its last token, with a state behind `rows`.
    fn holds(&self, ids: &[i32], marks: &[ImageId], rows: u64) -> bool {
        let store = self.cache.inner.lock().unwrap_or_else(|e| e.into_inner());
        store.find(self.id, self.tile, ids, marks, true, true).is_some_and(|f| f.pos >= rows)
    }

    /// The prompt in host memory that goes to disk next: its form, whole tiles, and itself, with the
    /// token ids of the file. It counts as settled from now on.
    fn due(&self) -> Option<(usize, u64, SavedPrompt)> {
        let prompts = self.cache.inner.lock().unwrap_or_else(|e| e.into_inner()).saved_prompts(self.id);
        prompts.into_iter().find_map(|mut p| {
            let form = form(&p.images, self.drive.stores.len())?;
            let tiles = save_tiles(self.drive.stores[form].save_at()?, &p.states, p.tokens.len() as u64, self.tile, self.every)?;
            p.tokens.truncate((tiles * self.tile) as usize + 1);
            self.done.lock().unwrap_or_else(|e| e.into_inner()).insert(name(form, &p.tokens)).then_some((form, tiles, p))
        })
    }

    /// Writes what the lanes save to host memory, until the model is unloaded.
    fn keep_saving(&self) {
        let mut seen = 0;
        while !self.stop.load(Relaxed) {
            let Some((form, tiles, SavedPrompt { entry, tokens: ids, images: marks, .. })) = self.due() else {
                seen = self.cache.wait_change(seen, Duration::from_millis(500));
                continue;
            };
            let (t0, rows, store) = (Instant::now(), tiles * self.tile, &self.drive.stores[form]);
            let body = self.contents.body(rows);
            let not = |why: String| self.tally.skip(rows, &why);
            match store.room(&ids, body) {
                Ok(true) => {}
                Ok(false) => continue,
                Err(why) => {
                    not(why);
                    continue;
                }
            }
            let mut card = Stream::new(InMemory { shelf: self, entry, ids: &ids, marks: &marks, tiles, cancel: None, segment: Vec::new() });
            match store.write(&ids, body, &mut card) {
                Ok(path) => {
                    self.drive.keep_speeds();
                    self.tally.wrote(body);
                    crate::log_behind!("[gaudium] saved prompts: {}", moved("saved", rows, body, t0, &path));
                }
                Err(Fault::File(why) | Fault::Slow(why)) => not(why),
                Err(Fault::Card(why)) => {
                    not(why);
                    // (it may come back to host memory whole)
                    self.done.lock().unwrap_or_else(|e| e.into_inner()).remove(&name(form, &ids));
                }
            }
        }
    }

    /// Brings the longest file of a prompt that `prompt` starts like to host memory, when it holds
    /// more than `above` rows.
    // TODO(rusty-bends-overhaul): an entry is one to resume from only behind the last block's
    // checksum.
    fn bring(&self, prompt: &[i32], marks: &[ImageId], above: u64, cancel: &AtomicBool) {
        let Some(form) = form(marks, self.drive.stores.len()) else { return };
        let gone = || cancel.load(Relaxed) || self.stop.load(Relaxed);
        // (only a request with a file waits for the one that comes in for another)
        // TODO(rusty-bends-overhaul): a request no file serves never waits for the file of another.
        let Some(file) = self.drive.look(form, prompt, above, self.tile, &gone).filter(|f| f.rows <= self.max_rows) else { return };
        let _one = self.incoming.lock().unwrap_or_else(|e| e.into_inner());
        if gone() {
            return;
        }
        let lock = || self.cache.inner.lock().unwrap_or_else(|e| e.into_inner());
        // (the one before may have brought it)
        let there = lock().find(self.id, self.tile, prompt, marks, true, true).map_or(0, |f| f.pos);
        if file.rows <= there {
            return;
        }
        let (t0, rows, other_build, body) = (Instant::now(), file.rows, file.other_build, self.contents.body(file.rows));
        let Some(file) = self.drive.offer(file, body, &gone) else { return };
        let (tiles, ids) = ( rows / self.tile, &prompt[..rows as usize + 1]);
        let not = |why: String| crate::log_behind!("[gaudium] saved prompts: not restored: {why}");
        let need = [self.tile_bytes as u64, self.state.iter().sum::<usize>() as u64];
        let opened = lock().open_incoming(self.id, self.tile, ids, marks, tiles, need);
        let entry = match opened {
            Ok(entry) => entry,
            Err(why) => return not(format!("{rows} rows on disk: {why}")),
        };
        let mut card = Stream::new(InMemory { shelf: self, entry, ids, marks, tiles, cancel: Some(cancel), segment: Vec::new() });
        let reading = file.read;
        let read = file.copy(&mut card, &gone).and_then(|path| {
            // (a file without a state: zeros stand for the one these lanes keep)
            let stateless = self.contents.state.is_empty() && self.contents.drafter.is_empty();
            let zeros = vec![0; if stateless { need[1] as usize } else { 0 }];
            card.write(&zeros).map_err(Fault::Card)?;
            Ok(path)
        });
        let mut store = lock();
        match read {
            Ok(path) => {
                crate::log_behind!("[gaudium] saved prompts: {}, to host memory; reading them takes about {:.1} s", moved("restored", rows, body, t0, &path), reading.as_secs_f64());
                if other_build {
                    warn_other_build();
                }
            }
            Err(Fault::File(why) | Fault::Card(why) | Fault::Slow(why)) => {
                // (the thread that reads the file has memory of its own: nobody writes to this entry any more)
                store.drop_incoming(entry);
                not(why);
            }
        }
        store.settle();
        self.cache.publish(&store);
    }
}

/// A prompt among the ones that were settled.
fn name(form: usize, ids: &[i32]) -> [u64; 2] {
    let bytes: Vec<u8> = (form as u64).to_le_bytes().into_iter().chain(ids.iter().flat_map(|t| t.to_le_bytes())).collect();
    digest128(&bytes)
}

/// The prompts of several lanes on disk.
pub(super) struct Files {
    shelf: Arc<Shelf>,
    saver: Option<JoinHandle<()>>,
    /// Longest wait for that thread at the end.
    most: Duration,
}

/// Counts a request that waits for a file, however its thread ends.
// TODO(rusty-bends-overhaul): the count is that of the threads that run, so saves go on again.
struct Fetching(Arc<Shelf>);

impl Fetching {
    fn new(shelf: Arc<Shelf>) -> Self {
        shelf.fetching.fetch_add(1, Relaxed);
        Self(shelf)
    }
}

impl Drop for Fetching {
    fn drop(&mut self) {
        self.0.fetching.fetch_sub(1, Relaxed);
    }
}

/// A request's file on its way to host memory. Dropped, it is no longer wanted.
pub(super) struct Fetch {
    done: Receiver<()>,
    cancel: Arc<AtomicBool>,
}

impl Fetch {
    /// Whether nothing is to be waited for any more, waiting `most` for it.
    // TODO(rusty-bends-overhaul): a thread that ends in any way ends the wait.
    pub(super) fn done(&self, most: Duration) -> bool {
        !matches!(self.done.recv_timeout(most), Err(RecvTimeoutError::Timeout))
    }
}

impl Drop for Fetch {
    fn drop(&mut self) {
        self.cancel.store(true, Relaxed);
    }
}

impl Files {
    /// The prompts on disk of a load whose lanes have the host sides `hosts`. `contents`: what a file
    /// holds, of any lane; `every`: the rows between positions that every load of the model goes on
    /// from; `stores`: one for each form of positions. `None`, with a line that says why, when it
    /// has none.
    pub(super) fn open(cfg: Option<&Config>, hosts: Option<&[HostSide]>, contents: impl FnOnce() -> Result<Contents>, every: u64, stores: impl FnOnce(&Config, &Contents) -> Result<Vec<Store>>) -> Result<Option<Self>> {
        let Some(cfg) = cfg else { return Ok(None) };
        let Some(host) = hosts.and_then(<[_]>::first) else {
            eprintln!("[gaudium] saved prompts: off ({FLAG_DIR} with several lanes needs host memory for prompts, --cache-ram, and a kept prompt position, and this load has not both)");
            return Ok(None);
        };
        let contents = contents()?;
        let stores = stores(cfg, &contents)?;
        let (cache, id, rows, state) = host.shelf();
        let shelf = Arc::new(Shelf::new(Drive::new(stores), Arc::clone(cache), id, rows, state, contents, every, None, Default::default())?);
        Self::run(shelf, cfg.save.is_some()).map(Some)
    }

    fn run(shelf: Arc<Shelf>, save: bool) -> Result<Self> {
        let saver = match save {
            true => {
                let shelf = Arc::clone(&shelf);
                let builder = std::thread::Builder::new().name("prompt-save".into());
                Some(threads::spawn_on(builder, move || shelf.keep_saving())?)
            }
            false => None,
        };
        Ok(Self { shelf, saver, most: END })
    }

    /// Looks for a file of a prompt that `prompt` starts like, longer than the `above` rows a request
    /// has without it (`None`: there can be none).
    pub(super) fn fetch(&self, prompt: Vec<i32>, marks: Vec<ImageId>, above: u64) -> Option<Fetch> {
        // TODO(rusty-bends-overhaul): a request no file serves waits for no thread and no other request.
        let (form, drive) = (form(&marks, self.shelf.drive.stores.len())?, &self.shelf.drive);
        if !drive.may_have(form, &prompt, above, self.shelf.tile) {
            return None;
        }
        let (tx, done) = channel();
        let (cancel, shelf) = (Arc::new(AtomicBool::new(false)), Arc::clone(&self.shelf));
        let gone = Arc::clone(&cancel);
        let wait = Fetching::new(shelf);
        let started = crate::threads::spawn_os(
            std::thread::Builder::new().name("prompt-fetch".into()),
            move || {
                wait.0.bring(&prompt, &marks, above, &gone);
                drop(wait);
                let _ = tx.send(());
            },
        );
        if let Err(e) = started {
            crate::log_behind!("[gaudium] saved prompts: not looked for: {e}");
            return None;
        }
        Some(Fetch { done, cancel })
    }

    /// How fast this load reads prompts: the lanes tell.
    pub(super) fn speed(&self) -> Arc<ReadSpeed> {
        Arc::clone(&self.shelf.drive.speed)
    }

    /// No request waits: what it measured is kept for the next load.
    pub(super) fn idle(&self) {
        self.shelf.drive.keep_speeds_aside();
    }

    /// What the saves came to (`None`: this load saves none).
    pub(super) fn stats(&self) -> Option<FileStats> {
        self.saver.is_some().then(|| self.shelf.tally.stats())
    }

    /// How the drive of a test gives the files from now on.
    #[cfg(test)]
    pub(super) fn stall(&self, stall: crate::prompt_store::Stall) {
        *self.shelf.drive.stores[0].stall.lock().unwrap() = stall;
    }

    /// How the drive of a test takes the files, and how long the end of these waits for it.
    #[cfg(test)]
    pub(super) fn stall_saves(&mut self, most: Duration) -> Arc<Mutex<crate::prompt_store::Stall>> {
        self.most = most;
        Arc::clone(&self.shelf.drive.stores[0].stall_rest)
    }

    /// No file comes in before this is dropped.
    #[cfg(test)]
    pub(super) fn hold(&self) -> std::sync::mpsc::Sender<()> {
        let (shelf, (tx, rx), (ready, held)) = (Arc::clone(&self.shelf), channel(), channel());
        std::thread::spawn(move || {
            let _one = shelf.incoming.lock().unwrap();
            ready.send(()).unwrap();
            let _ = rx.recv();
        });
        held.recv().unwrap();
        tx
    }
}

impl Drop for Files {
    fn drop(&mut self) {
        self.shelf.stop.store(true, Relaxed);
        // (it saves from host memory, which it keeps as long as it runs, and never asks the card)
        if let Some(saver) = self.saver.take() {
            end_of(saver, self.most);
        }
    }
}

impl Shelf {
    /// `rows` and `state`: how a tile of rows and a state lie in host memory. `places`: where in that state
    /// the parts of a file's lie, of a load that brings no file here (`None`: one is the other).
    // TODO(rusty-bends-overhaul): a file and a segment hold the same runs of rows, so one is the other
    // in another order.
    #[allow(clippy::too_many_arguments)]
    fn new(
        drive: Drive, cache: Arc<SharedCache>, id: EngineId, rows: &RowSet, state: &[(u64, u64)], contents: Contents, every: u64,
        places: Option<Vec<(u64, u64)>>, (tally, done): (Arc<Tally>, Settled),
    ) -> Result<Self> {
        let tile = rows.tile();
        contents.check_rows(rows, every)?;
        if places.is_none() {
            contents.check_state(state)?;
            // TODO(rusty-bends-overhaul): no lane's file holds a drafter's bytes without that drafter's name.
            if !contents.drafter.is_empty() && drive.stores.iter().any(|s| !s.has_drafter()) {
                return Err(format!("{FLAG_DIR}: a drafter's state without the drafter's name").into());
            }
        }
        let state: Vec<usize> = state.iter().map(|r| r.1 as usize).collect();
        let whole: usize = state.iter().sum();
        let places: Vec<(usize, usize)> = places.map_or_else(|| vec![(0, whole)], |p| p.into_iter().map(|(at, n)| (at as usize, n as usize)).collect());
        if places.iter().any(|&(at, n)| at + n > whole) {
            return Err(format!("{FLAG_DIR}: a part of a file lies outside a kept position").into());
        }
        Ok(Self {
            drive,
            cache,
            id,
            tile,
            tile_bytes: rows.tile_bytes() as usize,
            pieces: rows.piece_bytes(),
            order: Order { runs: rows.runs(), group: contents.group as usize, groups: (tile / contents.group) as usize },
            state,
            places,
            tally,
            done,
            max_rows: rows.tiles() * tile,
            contents,
            every,
            stop: AtomicBool::new(false),
            fetching: AtomicUsize::new(0),
            incoming: Mutex::new(()),
        })
    }
}

/// Refuses `--prompt-store` for a load of several lanes that its server gives no host memory.
// TODO(rusty-bends-overhaul): asked before the card is opened.
pub(super) fn check_lanes(cfg: &super::EngineConfig) -> std::result::Result<(), String> {
    let Some(store) = &cfg.prompt_store else { return Ok(()) };
    Store::check_dir(store)?;
    if cfg.lanes > 1 && super::direct_lanes::stores(cfg.lanes) && cfg.cache_ram_asked && cfg.host_cache.is_none() {
        return Err(format!("{FLAG_DIR} and {FLAG_SAVE} with several lanes go through host memory, and --cache-ram 0 gives none"));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::engine::direct_host::LaneRows;
    use crate::engine::qwen3::host_tier::block_sum;
    use g2cf_exec::arena::Arena;

    const BASE: u64 = 0x1001_6000_8000_0000;
    /// Bytes of the parts of a state.
    const STATE: [u64; 2] = [128 * 3, 128 * 40];

    /// Device memory from [`BASE`] on.
    struct Memory(Vec<u8>);

    impl Memory {
        fn copy(&mut self, pieces: &[Piece], to_card: bool) {
            for p in pieces {
                let own = &mut self.0[(p.dev - BASE) as usize..][..p.len];
                // SAFETY: the test's pieces lie in one live buffer of the host.
                let host = unsafe { std::slice::from_raw_parts_mut(p.host, p.len) };
                if to_card { own.copy_from_slice(host) } else { host.copy_from_slice(own) }
            }
        }
    }

    /// One lane's rows and state in memory of the test.
    struct Fake<'a>(Parts<'a>, &'a mut Memory);

    impl Windows for Fake<'_> {
        fn bytes(&self, i: usize) -> usize {
            self.0.bytes(i)
        }
        fn load(&mut self, i: usize, out: &mut [u8]) -> std::result::Result<(), String> {
            self.1.copy(&self.0.pieces(i, out.as_mut_ptr())?, false);
            Ok(())
        }
        fn store(&mut self, i: usize, data: &[u8]) -> std::result::Result<(), String> {
            self.1.copy(&self.0.pieces(i, data.as_ptr().cast_mut())?, true);
            Ok(())
        }
    }

    /// Two caches of 2 heads x 64 bytes and two of 256 bytes in one run, of `chunks` x 4,096 rows;
    /// a state; and room for the first rows of a lane that keeps them apart.
    fn contents(chunks: u64) -> (Contents, Vec<Span>) {
        let slab = Arena::hbm(BASE, 128 << 20).unwrap().backing();
        let part = |from: u64, heads: u64, row: u64| {
            let bytes = chunks * 4096 * heads * row;
            let caches = (0..2).map(|i| slab.subspan(from + i * bytes, bytes).unwrap()).collect();
            SavedRows { caches, chunk_rows: 4096, heads, row_bytes: row, block: 128 }
        };
        let state = [slab.subspan(100 << 20, STATE[0]).unwrap(), slab.subspan(101 << 20, STATE[1]).unwrap()];
        let first = (0..6).map(|i| slab.subspan((102 << 20) + i * 256, if i < 4 { 128 } else { 256 }).unwrap()).collect();
        (Contents { rows: vec![part(0, 2, 64), part(40 << 20, 1, 256)], group: 512, state: state.into(), drafter: vec![] }, first)
    }

    fn noise(n: usize, seed: usize) -> Vec<u8> {
        (0..n).map(|i| (i.wrapping_mul(31) ^ (i >> 7) ^ (i >> 15) ^ seed) as u8).collect()
    }

    #[test]
    fn a_file_holds_the_same_bytes_for_any_context_and_window() {
        // 5,000 rows are 10 groups: a file of one load, read back by one with twice the context
        let ((short, _), (long, _)) = (contents(2), contents(4));
        assert_eq!(short.layout(), long.layout());
        let body = short.body(5000);
        assert_eq!((body, long.body(5000)), ([10 * 512 * (4 * 64 + 2 * 256) + STATE[0] + STATE[1], 0], body));
        let file = noise(body[0] as usize, 1);
        for (of, step) in [(&short, 1 << 20), (&long, 777), (&short, file.len())] {
            let (mut memory, rows) = (Memory(vec![9; 128 << 20]), of.grouped().unwrap());
            let mut card = Stream::new(Fake(of.parts(&rows, 5000), &mut memory));
            file.chunks(step).for_each(|part| card.write(part).unwrap());
            assert!(card.buf.is_empty());
            let mut card = Stream::new(Fake(of.parts(&rows, 5000), &mut memory));
            let mut back = Vec::new();
            while back.len() < file.len() {
                back.extend(card.read(300_007.min(file.len() - back.len())).unwrap());
            }
            assert!(back == file, "steps of {step}");
        }
    }

    #[test]
    fn a_tile_of_a_lane_in_host_memory_holds_the_rows_of_a_file_in_another_order() {
        let (of, first) = contents(4);
        let (rows, mut card) = (of.grouped().unwrap(), Memory(noise(128 << 20, 5)));
        let bytes = of.body(4096)[0] as usize;
        let file = Stream::new(Fake(of.parts(&rows, 4096), &mut card)).read(bytes).unwrap();
        // the lane keeps row 0 of every head apart, and what lies in its place is a parked step's
        let row = |c: usize| if c < 4 { 64 } else { 256 };
        for tile in [512u64, 2048] {
            let mut memory = Memory(card.0.clone());
            let lane = |first: Vec<Span>| LaneRows { rows: of.rows.clone(), first, slots: vec![of.state.clone()] }.layout(tile).unwrap().rows;
            let plain = lane(vec![]);
            let mut whole = vec![0u8; plain.tile_bytes() as usize];
            let mut pieces = Vec::new();
            plain.tile_pieces(0, whole.as_mut_ptr(), &mut pieces).unwrap();
            // (where row 0 of each head lies on the card is where its run starts in the segment)
            let mut at = 0;
            let starts: Vec<usize> = plain.runs().iter().map(|r| { at += r * tile as usize; at - r * tile as usize }).collect();
            for (c, s) in starts.iter().enumerate() {
                let p = pieces.iter().find(|p| p.host as usize == whole.as_ptr() as usize + s).unwrap();
                let (from, to) = ((p.dev - BASE) as usize, (first[c].address() - BASE) as usize);
                memory.0.copy_within(from..from + row(c), to);
                memory.0[from..from + row(c)].fill(0xEE);
            }
            let apart = lane(first.clone());
            assert_eq!((apart.runs(), apart.tile_bytes()), (plain.runs(), plain.tile_bytes()));
            let order = Order { runs: apart.runs(), group: 512, groups: (tile / 512) as usize };
            let mut found = Vec::new();
            for t in 0..4096 / tile {
                let mut segment = vec![0u8; apart.tile_bytes() as usize];
                let mut pieces = Vec::new();
                apart.tile_pieces(t, segment.as_mut_ptr(), &mut pieces).unwrap();
                memory.copy(&pieces, false);
                let lens = apart.piece_bytes();
                assert_eq!(lens, pieces.iter().map(|p| p.len).collect::<Vec<_>>());
                assert!(sum_block(&segment, &lens).is_some());
                let mut part = vec![0u8; segment.len()];
                order.walk(|file, at, n| part[file..file + n].copy_from_slice(&segment[at..at + n]));
                // and back: every byte once
                let mut again = vec![0u8; segment.len()];
                order.walk(|file, at, n| again[at..at + n].copy_from_slice(&part[file..file + n]));
                assert!(again == segment);
                found.extend(part);
            }
            assert!(found == file[..found.len()] && found.len() + (STATE[0] + STATE[1]) as usize == file.len(), "tiles of {tile}");
        }
    }

    impl crate::engine::direct_host::Port for &mut Memory {
        fn read(&mut self, dev: u64, bytes: u64, each: &mut dyn FnMut(&[u8])) -> std::result::Result<(), String> {
            each(&self.0[(dev - BASE) as usize..][..bytes as usize]);
            Ok(())
        }
        fn write(&mut self, _: u64, _: &[u8]) -> std::result::Result<(), String> {
            Err("not written here".into())
        }
    }

    #[test]
    fn a_block_has_the_checksum_its_copy_from_the_card_gave_it() {
        use crate::engine::direct_host::PortCopier;
        use crate::engine::qwen3::host_tier::Copier;
        let (of, first) = contents(4);
        let lane = LaneRows { rows: of.rows.clone(), first, slots: vec![of.state.clone()] }.layout(2048).unwrap();
        let mut memory = Memory(noise(128 << 20, 8));
        let mut segment = vec![0u8; lane.rows.tile_bytes() as usize];
        let mut pieces = Vec::new();
        lane.rows.tile_pieces(1, segment.as_mut_ptr(), &mut pieces).unwrap();
        let sums = PortCopier(&mut memory).to_host(&pieces, &mut || false).unwrap().2;
        assert_eq!(sum_block(&segment, &lane.rows.piece_bytes()), block_sum(&sums, 0, sums.len()));
        segment[77] ^= 1;
        assert_ne!(sum_block(&segment, &lane.rows.piece_bytes()), block_sum(&sums, 0, sums.len()));
    }

    /// The state of a lane that drafts is a file's two parts, the target's and the drafter's, one behind the
    /// other: any other state, and a drafter without a name, is refused.
    #[test]
    fn a_lane_fills_a_file_with_the_targets_state_and_then_the_drafters() {
        let (mut of, first) = contents(4);
        let [target, drafter] = of.state[..] else { panic!("two parts") };
        of.state = vec![target];
        let keeps = |slot: Vec<Span>| LaneRows { rows: of.rows.clone(), first: first.clone(), slots: vec![slot] };
        let both = keeps(vec![target, drafter]);
        assert!(of.check_lane(&both, 1024, 1024).unwrap_err().contains("not the one of a file"));
        of.drafter = vec![drafter];
        for tile in [512, 1024] {
            of.check_lane(&both, tile, 1024).unwrap();
        }
        let short = drafter.subspan(0, drafter.bytes() - 128).unwrap();
        for other in [vec![target], vec![drafter], vec![drafter, target], vec![target, short]] {
            assert!(of.check_lane(&keeps(other), 1024, 1024).is_err());
        }
        assert!(of.check_lane(&both, 256, 1024).is_err() && of.check_lane(&both, 1024, 700).is_err());
        // (rows are all there is: whatever a lane keeps in the place of a state is not looked at)
        (of.state, of.drafter) = (vec![], vec![]);
        of.check_lane(&both, 1024, 1024).unwrap();
    }

    /// A table of three positions that has read `prompt`.
    fn table_of(prompt: &[i32], images: &[ImageId], row: u64) -> PrefixCache {
        let mut t = PrefixCache::new(1024, 3, 1, true, 0);
        t.keep_at(row);
        t.plan(prompt, images, true, false);
        t.tiles_done(prompt, images, prompt.len() as u64 / 1024);
        t.prefill_end(prompt, images, prompt.len() as u64);
        t.request_end(true, prompt.len() as u64);
        t
    }

    fn dir(name: &str) -> std::path::PathBuf {
        let dir = std::env::temp_dir().join(format!("gaudium-disk-{}-{name}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        dir
    }

    /// Parts of 100 bytes, each of its number; `at`: how many were asked for.
    struct Numbered(usize);

    impl Windows for Numbered {
        fn bytes(&self, _: usize) -> usize {
            100
        }
        fn load(&mut self, i: usize, out: &mut [u8]) -> std::result::Result<(), String> {
            assert_eq!(i, self.0);
            self.0 += 1;
            out.fill(i as u8);
            Ok(())
        }
        fn store(&mut self, _: usize, _: &[u8]) -> std::result::Result<(), String> {
            unreachable!()
        }
    }

    #[test]
    fn the_prompt_on_the_card_is_written_at_the_position_its_file_names() {
        let prompt: Vec<i32> = (0..10_000).collect();
        for (at, len, rows) in [(SaveAt::Last, 10_000, Some(9216)), (SaveAt::Row(3000), 10_000, Some(2048)), (SaveAt::Row(3000), 2_500, None), (SaveAt::Last, 900, None)] {
            let d = dir("held");
            let (cfg, store) = crate::prompt_store::of_test(&d, Some(at));
            let saver = Saver::new(&cfg, vec![store]);
            let table = table_of(&prompt[..len], &[], if let SaveAt::Row(n) = at { n } else { 0 });
            let held = held(&table, &saver.drive.stores, 1024);
            assert_eq!(held.as_ref().map(|h| h.rows), rows, "{at:?} of {len}");
            assert_eq!(held.as_ref().map(|h| h.rows), save_row(at, len as u64, 1024));
            if let Some(h) = held {
                assert_eq!(h.ids, prompt[..h.rows as usize + 1]);
                assert!(table.held_slots().contains(&(h.tiles, h.slot)));
            }
            let _ = std::fs::remove_dir_all(&d);
        }
    }

    #[test]
    fn a_file_ends_where_loads_with_wider_tiles_go_on_too() {
        let prompt: Vec<i32> = (0..30_000).collect();
        for (len, rows) in [(29_938u64, 29_824), (29_986, 29_952)] {
            let d = dir("grid");
            let (cfg, store) = crate::prompt_store::of_test(&d, Some(SaveAt::Last));
            let saver = Saver::new(&cfg, vec![store]);
            // positions 64 rows apart; with host memory the same model keeps them 128 rows apart
            let mut t = PrefixCache::new(64, 8, 1, true, 0);
            let p = &prompt[..len as usize];
            t.plan(p, &[], true, false);
            t.tiles_done(p, &[], len / 64);
            t.prefill_end(p, &[], len);
            t.request_end(true, len);
            assert_eq!(held(&t, &saver.drive.stores, 128).unwrap().rows, rows);
            assert_eq!(save_row(SaveAt::Last, len, 128), Some(rows));
            let _ = std::fs::remove_dir_all(&d);
        }
    }

    /// The drive hangs while a prompt is written: the end of the load, or of a program that ends behind its
    /// reply, waits a moment and leaves the thread alone, which finishes the file when the drive goes on.
    #[test]
    fn a_drive_that_hangs_does_not_hold_up_the_end_of_a_load() {
        use crate::prompt_store::{at_once, Stall};
        for ends in [false, true] {
            let d = dir(if ends { "hang-ends" } else { "hang" });
            let (cfg, store) = crate::prompt_store::of_test(&d, Some(SaveAt::Last));
            // The simulated clock starts charging the deadline only when the writer hangs.
            let store = store.in_test_time();
            let stall = Arc::clone(&store.stall_rest);
            let mut saver = Saver::new(&Config { ends, ..cfg }, vec![store]);
            saver.most = Duration::from_secs(2);
            *stall.lock().unwrap() = Stall { from: 0, each: Stall::HANGS };
            let tally = at_once(move || {
                let prompt: Vec<i32> = (0..5_000).collect();
                let held = held(&table_of(&prompt, &[], 0), &saver.drive.stores, 1024).unwrap();
                assert_eq!(saver.write(held, [700, 0], &mut Numbered(0), 7, &mut || false).unwrap(), Passed::All);
                Arc::clone(&saver.tally)
            });
            assert_eq!((tally.stats(), files_in(&d)), (FileStats { skipped: 1, ..FileStats::default() }, 0), "ends: {ends}");
            *stall.lock().unwrap() = Stall::default();
            while files_in(&d) == 0 {
                std::thread::sleep(Duration::from_millis(1));
            }
            let _ = std::fs::remove_dir_all(&d);
        }
    }

    /// Parts of a block of the store each.
    struct Blocks;

    impl Windows for Blocks {
        fn bytes(&self, _: usize) -> usize {
            crate::prompt_store::BLOCK
        }
        fn load(&mut self, _: usize, out: &mut [u8]) -> std::result::Result<(), String> {
            out.fill(7);
            Ok(())
        }
        fn store(&mut self, _: usize, _: &[u8]) -> std::result::Result<(), String> {
            unreachable!()
        }
    }

    /// The drive hangs with most of a prompt still on the card, and no request will come to end the wait.
    #[test]
    fn a_program_that_ends_gives_up_a_prompt_the_drive_does_not_take() {
        use crate::prompt_store::{at_once, Stall, BLOCK};
        let d = dir("hang-parts");
        let (cfg, store) = crate::prompt_store::of_test(&d, Some(SaveAt::Last));
        let store = store.in_test_time();
        let stall = Arc::clone(&store.stall_rest);
        let mut saver = Saver::new(&Config { ends: true, ..cfg }, vec![store]);
        saver.most = Duration::from_millis(50);
        *stall.lock().unwrap() = Stall { from: 1, each: Stall::HANGS };
        let (parts, body) = (20, [20 * BLOCK as u64, 0]);
        let tally = at_once(move || {
            let prompt: Vec<i32> = (0..5_000).collect();
            let now = |saver: &Saver| held(&table_of(&prompt, &[], 0), &saver.drive.stores, 1024).unwrap();
            assert_eq!(saver.write(now(&saver), body, &mut Blocks, parts, &mut || false).unwrap(), Passed::Hung);
            // nothing is left to wait for, and the prompt is not tried again
            assert!(!saver.busy() && saver.settled(&now(&saver)));
            Arc::clone(&saver.tally)
        });
        assert_eq!(tally.stats(), FileStats { skipped: 1, ..FileStats::default() });
        // the drive goes on: the thread finds that parts are missing, and leaves no file
        *stall.lock().unwrap() = Stall::default();
        while Arc::strong_count(&tally) > 1 {
            std::thread::sleep(Duration::from_millis(1));
        }
        assert_eq!((files_in(&d), tally.stats().skipped), (0, 1));
        let _ = std::fs::remove_dir_all(&d);
    }

    fn files_in(d: &Path) -> usize {
        std::fs::read_dir(d).unwrap().flatten().filter(|f| f.path().extension().is_some_and(|e| e == "prompt")).count()
    }

    #[test]
    fn a_saved_prompt_does_not_come_back_under_weights_changed_in_place() {
        use crate::prompt_store::Key;
        let d = dir("weights");
        let model = d.join("model");
        std::fs::create_dir_all(model.join("shards")).unwrap();
        std::fs::write(model.join("config.json"), "{}").unwrap();
        std::fs::write(model.join("tokenizer.json"), "{}").unwrap();
        std::fs::write(model.join("model.safetensors.index.json"), r#"{"weight_map":{"a":"shards/one.safetensors"}}"#).unwrap();
        let shard = model.join("shards/one.safetensors");
        std::fs::write(&shard, vec![0; 1 << 20]).unwrap();
        let (cfg, _) = crate::prompt_store::of_test(&d.join("store"), Some(SaveAt::Last));
        // a start of the engine: it takes the key anew
        let start = || Store::new(&cfg, Key(vec![("target", fingerprint(&model, true).unwrap())])).in_any_room();
        let prompt: Vec<i32> = (0..40).collect();
        struct Bytes;
        impl Card for Bytes {
            fn read(&mut self, n: usize) -> std::result::Result<Vec<u8>, String> {
                Ok(vec![5; n])
            }
            fn write(&mut self, _: &[u8]) -> std::result::Result<(), String> {
                Ok(())
            }
        }
        start().write(&prompt[..33], [4096, 0], &mut Bytes).unwrap();
        assert!(start().find(&prompt, 0, 4).is_some(), "the unchanged folder after a restart");
        // other weights of the same size, outside every sample
        let mut weights = std::fs::read(&shard).unwrap();
        weights[200 << 10] = 1;
        let before = std::fs::metadata(&shard).unwrap().modified().unwrap();
        std::fs::write(&shard, weights).unwrap();
        std::fs::File::options().write(true).open(&shard).unwrap().set_modified(before + Duration::from_millis(1)).unwrap();
        assert!(start().find(&prompt, 0, 4).is_none());
        std::fs::remove_dir_all(&d).unwrap();
    }

    #[test]
    fn a_write_gives_way_at_once_and_leaves_no_file_then_ends_whole() {
        let d = dir("way");
        let (cfg, store) = crate::prompt_store::of_test(&d, Some(SaveAt::Last));
        let mut saver = Saver::new(&cfg, vec![store]);
        let prompt: Vec<i32> = (0..5_000).collect();
        let table = table_of(&prompt, &[], 0);
        let now = |saver: &Saver| held(&table, &saver.drive.stores, 1024).unwrap();
        let there = || std::fs::read_dir(&d).unwrap().flatten().map(|f| f.file_name().into_string().unwrap()).filter(|f| !f.starts_with(".speed")).collect::<Vec<_>>();
        let body = [700, 0];
        // a request comes behind the third part
        let (mut from, mut asked) = (Numbered(0), 0);
        let mut stop = || { asked += 1; asked > 3 };
        let first = now(&saver);
        assert!(!saver.settled(&first));
        assert_eq!(saver.write(first, body, &mut from, 7, &mut stop).unwrap(), Passed::GaveWay);
        assert!(from.0 <= 3, "{} parts were copied after a request came", from.0);
        assert!(saver.finished(&mut || false));
        assert_eq!((there(), saver.tally.stats()), (vec![], FileStats::default()));
        // the card is idle again: the same prompt from its start
        let again = now(&saver);
        assert!(!saver.settled(&again));
        assert_eq!(saver.write(again, body, &mut Numbered(0), 7, &mut || false).unwrap(), Passed::All);
        assert!(saver.finished(&mut || false));
        assert_eq!((there().len(), saver.tally.stats()), (1, FileStats { saved: 1, saved_bytes: 700, skipped: 0 }));
        // another load finds it there: it is settled, and neither written again nor counted
        let mut next = Saver::new(&cfg, vec![crate::prompt_store::of_test(&d, Some(SaveAt::Last)).1]);
        let (same, before) = (now(&next), std::fs::read_dir(&d).unwrap().flatten().find(|f| !f.file_name().to_string_lossy().starts_with('.')).unwrap().metadata().unwrap().modified().unwrap());
        next.write(same, body, &mut Numbered(0), 7, &mut || false).unwrap();
        assert!(next.finished(&mut || false) && next.settled(&now(&next)));
        assert_eq!(next.tally.stats(), FileStats::default());
        assert_eq!(std::fs::read_dir(&d).unwrap().flatten().find(|f| !f.file_name().to_string_lossy().starts_with('.')).unwrap().metadata().unwrap().modified().unwrap(), before);
        assert!(saver.settled(&now(&saver)));
        struct Got(Vec<u8>);
        impl Card for Got {
            fn read(&mut self, _: usize) -> std::result::Result<Vec<u8>, String> {
                unreachable!()
            }
            fn write(&mut self, data: &[u8]) -> std::result::Result<(), String> {
                self.0.extend_from_slice(data);
                Ok(())
            }
        }
        let mut got = Got(vec![]);
        saver.drive.stores[0].find(&prompt, 0, 1024).unwrap().read(body, &mut got).unwrap();
        assert!(got.0.len() == 700 && got.0.iter().enumerate().all(|(i, b)| *b as usize == i / 100));
        let _ = std::fs::remove_dir_all(&d);
    }

    #[test]
    fn a_drive_that_hangs_never_holds_a_request_up() {
        let (tx, rx) = sync_channel(1);
        let (mut from, t0) = (Numbered(0), Instant::now());
        // nobody takes a part: the request comes 20 ms later
        let mut stop = || t0.elapsed() > Duration::from_millis(20);
        assert_eq!(pass_on(&mut from, 100, &tx, None, &mut stop, None), Ok(Passed::GaveWay));
        assert_eq!(from.0, 2);
        // the writer has given up
        drop(rx);
        assert_eq!(pass_on(&mut Numbered(0), 100, &tx, None, &mut || false, None), Ok(Passed::Refused));
    }

    #[test]
    fn a_file_that_cannot_be_written_is_counted_once_and_not_tried_again() {
        let d = dir("refused");
        let (cfg, store) = crate::prompt_store::of_test(&d, Some(SaveAt::Last));
        let mut saver = Saver::new(&cfg, vec![store]);
        let table = table_of(&(0..5_000).collect::<Vec<i32>>(), &[], 0);
        std::fs::remove_dir_all(&d).unwrap();
        let held = || held(&table, &saver.drive.stores, 1024).unwrap();
        let (first, second) = (held(), held());
        let _ = saver.write(first, [700, 0], &mut Numbered(0), 7, &mut || false).unwrap();
        assert!(saver.finished(&mut || false));
        assert_eq!(saver.tally.stats(), FileStats { saved: 0, saved_bytes: 0, skipped: 1 });
        assert!(saver.settled(&second));
        assert_eq!(saver.tally.stats().skipped, 1);
    }

    #[test]
    fn a_kept_position_names_each_part_of_a_file_whatever_its_order() {
        let slab = Arena::hbm(BASE, 1 << 20).unwrap().backing();
        let at = |from: u64, n: u64| slab.subspan(from, n).unwrap();
        let live = [at(4096, 1024), at(0, 512), at(8192, 2048)];
        // the file's order differs, one part is a piece of a span, and one span is in no file
        assert_eq!(places(&live, &[at(8192, 2048), at(4224, 128)]).unwrap(), [(1536, 2048), (128, 128)]);
        assert!(places(&live, &[at(2048, 128)]).is_err() && places(&live, &[at(384, 256)]).is_err());
    }

    /// What a request reads that allows no reuse is neither written to a file nor counted as skipped, and
    /// no request goes on from it. A chat it goes on from is written as if it had not come.
    #[test]
    fn a_prompt_that_allows_no_reuse_is_not_one_to_write() {
        let dir = dir("no-reuse");
        let (cfg, store) = crate::prompt_store::of_test(&dir, Some(SaveAt::Last));
        let saver = Saver::new(&cfg, vec![store]);
        let (chat, longer, other) = (vec![7; 3_000], vec![7; 6_000], vec![8; 4_000]);
        let mut t = PrefixCache::new(512, 3, 8, true, 0);
        for (p, wanted, rows, left) in [(&chat, true, 2_560, 3_000), (&longer, false, 2_560, 3_000), (&longer, true, 5_632, 6_000), (&other, false, 0, 0), (&other, true, 3_584, 4_000)] {
            t.plan(p, &[], wanted, false);
            t.tiles_done(p, &[], p.len() as u64 / 512);
            t.prefill_end(p, &[], p.len() as u64);
            t.request_end(true, p.len() as u64);
            assert_eq!(held(&t, &saver.drive.stores, 512).map_or(0, |h| h.rows), rows, "{} tokens", p.len());
            assert_eq!((t.held().0.len(), t.peek(&longer, &[], true, false).resume > 0), (left, rows > 0 && p[0] == 7));
        }
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn a_prompt_is_saved_at_a_kept_position_before_its_end() {
        assert_eq!(save_row(SaveAt::Last, 262_000, 1024), Some(261_120));
        assert_eq!(save_row(SaveAt::Row(200_000), 262_000, 1024), Some(199_680));
        for (at, len) in [(SaveAt::Last, 1000), (SaveAt::Row(1023), 262_000), (SaveAt::Row(262_144), 262_144)] {
            assert_eq!(save_row(at, len, 1024), None);
        }
        for len in 1..5000 {
            assert!(save_row(SaveAt::Last, len, 512).is_none_or(|r| r + 1 < len && r % 512 == 0));
        }
    }

    #[test]
    fn a_chat_of_several_lanes_is_saved_where_any_load_can_go_on() {
        let states = [2, 9, 17, 19];
        let of = |at, len, every| save_tiles(at, &states, len, 512, every);
        // row 19 x 512 is no multiple of 1,024, and none of those is near enough
        assert_eq!(of(SaveAt::Last, 10_000, 512), Some(19));
        assert_eq!(of(SaveAt::Last, 10_000, 1024), Some(19));
        assert_eq!(save_tiles(SaveAt::Last, &[2, 18, 19], 10_000, 512, 1024), Some(18));
        // the last row of a prompt is always read again
        assert_eq!(of(SaveAt::Last, 19 * 512, 512), Some(17));
        assert_eq!(of(SaveAt::Row(9 * 512 + 100), 10_000, 512), Some(9));
        assert_eq!((of(SaveAt::Row(1000), 10_000, 512), of(SaveAt::Last, 1024, 512)), (None, None));
    }

    #[test]
    fn only_prompts_of_tokens_alone_have_files() {
        let long = positions_id(Positions::Long).unwrap();
        assert_eq!((form(&[], 1), form(&[long], 2), form(&[long], 1)), (Some(0), Some(1), None));
        let picture = ImageId { rows: 4, cols: 4, ..long };
        assert_eq!((form(&[picture], 2), form(&[long, picture], 2)), (None, None));
    }
}
