//! Prompts of a Direct engine on disk (`--prompt-store`, [`crate::prompt_store`]): what a file holds
//! of one, and how it gets there and back.
//!
//! A file holds the same bytes whatever load wrote it ([`Contents`]): the rows in groups of
//! [`Contents::group`], in each group cache after cache and head after head, then the target's state,
//! then the drafter's. So a prompt that one lane saved comes back into a load of several, with
//! another context, and the other way round.
//!
//! - **One lane** ([`Disk`]): the engine writes the file from the card while it reads the prompt, and
//!   copies one back before the prompt starts.
//! - **Several lanes** ([`Files`]): no lane waits for the disk. A thread writes what the lanes'
//!   prompts left in host memory ([`super::direct_host`]), and a request whose prompt a file holds
//!   waits ([`Fetch`]) until another has brought it there; then it comes to the card like any other
//!   prompt of the host memory. The lanes between them only ever wait for the store's lock, which
//!   both hold for one small copy at a time.
use super::direct_host::{sum_block, with_copies, HostSide, SavedRows};
use super::qwen3::host_tier::{range_pieces, RowSet};
use super::qwen3::prefix_cache::ImageId;
use super::rope::{positions_id, Positions};
use crate::cache_ram::{digest128, EngineId, SavedPrompt, SharedCache};
use crate::prompt_store::{kernels_id, switches, Body, Card, Config, Fault, SaveAt, Saved, Store, FLAG_DIR, FLAG_SAVE};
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
        atomic::{AtomicBool, AtomicUsize, Ordering::Relaxed},
        mpsc::{channel, Receiver, RecvTimeoutError},
        Arc, Mutex,
    },
    thread::JoinHandle,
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

/// What a checkpoint is, for a key: its files (`target`: a target's, or a drafter's).
pub(super) fn fingerprint(dir: &Path, target: bool) -> Result<String> {
    let mut h = Sha256::new();
    crate::dfusion::checkpoint_fingerprint(dir, &mut h, target).map_err(|e| format!("{FLAG_DIR}: {}: {e}", dir.display()))?;
    Ok(h.finalize_hex())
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
        with_copies(self.session, self.areas, self.guard, &mut |copier| Ok(copier.to_device(&pieces).map(|_| ())?)).map_err(|e| e.to_string())
    }
}

/// The row a prompt of `len` tokens is saved at, in tiles of `tile` rows (`None`: it has none).
// TODO(rusty-bends-overhaul): the row is a whole number of tiles, above 0 and below the last
// token of the prompt.
pub(super) fn save_row(at: SaveAt, len: u64, tile: u64) -> Option<u64> {
    let last = crate::verified::pc_anchor_tiles(len, tile) * tile;
    let row = match at {
        SaveAt::Last => last,
        SaveAt::Row(n) => n / tile * tile,
    };
    (row > 0 && row <= last).then_some(row)
}

/// Prompts of an engine of one lane kept on disk: the live state behind a kept position and the rows
/// below it, moved through the session's staging buffer.
pub(super) struct Disk {
    /// One for each form of positions.
    stores: Vec<Store>,
    /// The allocations the state lies in.
    areas: Vec<ResidentBuffer>,
    contents: Contents,
    rows: RowSet,
    /// Where this request saves: its form of positions, the rows, and the token ids of the file.
    due: Option<(usize, u64, Vec<i32>)>,
}

impl Disk {
    /// The caches and the state of `contents` lie in `areas`.
    pub(super) fn new(stores: Vec<Store>, areas: Vec<ResidentBuffer>, contents: Contents) -> Result<Self> {
        let rows = contents.grouped()?;
        let all = contents.rows.iter().flat_map(|p| &p.caches).chain(&contents.state).chain(&contents.drafter);
        if let Some(s) = all.into_iter().find(|s| !areas.iter().any(|a| a.span().contains(**s))) {
            return Err(format!("saved state at {:#x} outside its allocations", s.address()).into());
        }
        Ok(Self { stores, areas, contents, rows, due: None })
    }

    /// Decides where the request with this prompt, that starts at row `from`, is saved. `whole`:
    /// the state it leaves is one any later request can take.
    pub(super) fn plan(&mut self, form: usize, prompt: &[i32], from: u64, tile: u64, whole: bool) -> Result<()> {
        self.forget();
        let store = self.stores.get(form).ok_or("no store for this form of positions")?;
        let Some(at) = store.save_at() else { return Ok(()) };
        let len = prompt.len() as u64;
        let not = |why: String| eprintln!("[gaudium] saved prompts: this prompt of {len} tokens is not saved: {why}");
        let Some(row) = save_row(at, len, tile) else {
            not(format!("it has no position to save, which are {tile} rows apart{}", if at == SaveAt::Last { "" } else { ", at the row asked for" }));
            return Ok(());
        };
        if !whole {
            not("the request does not run the drafter's part of the prompt".into());
            return Ok(());
        }
        if from > row {
            not(format!("the card already held {from} rows of it, and it would be saved at row {row}"));
            return Ok(());
        }
        let ids = &prompt[..row as usize + 1];
        match store.room(ids, self.contents.body(row)) {
            Ok(true) => self.due = Some((form, row, ids.to_vec())),
            Ok(false) => not("it is there already".into()),
            Err(why) => not(why),
        }
        Ok(())
    }

    /// A new request: nothing of the one before it, which may have been cancelled, is saved.
    // TODO(rusty-bends-overhaul): a state is only ever saved under the token ids of its request.
    pub(super) fn forget(&mut self) {
        self.due = None;
    }

    /// The row this request is saved at.
    pub(super) fn due(&self) -> Option<u64> {
        self.due.as_ref().map(|d| d.1)
    }

    fn on_card<'a>(&'a self, session: &'a mut DagSession, rows: u64, guard: Guard<'a>) -> Stream<OnCard<'a>> {
        Stream::new(OnCard { session, areas: &self.areas, guard, parts: self.contents.parts(&self.rows, rows) })
    }

    /// The live state is the one after `end` rows: save it when it is due there.
    /// `whole`: any later request can go on from this state. A file that cannot be written is
    /// logged, and the request goes on.
    pub(super) fn save(&mut self, session: &mut DagSession, end: u64, whole: bool, guard: Guard) -> Result<()> {
        let Some((form, row, ids)) = self.due.take_if(|d| d.1 <= end) else {
            return Ok(());
        };
        if !whole || row != end {
            eprintln!("[gaudium] saved prompts: not saved: the prompt went past row {row} without a state to keep there");
            return Ok(());
        }
        let (t0, body) = (Instant::now(), self.contents.body(row));
        match self.stores[form].write(&ids, body, &mut self.on_card(session, row, guard)) {
            Ok(path) => eprintln!("[gaudium] saved prompts: {}", moved("saved", row, body, t0, &path)),
            Err(Fault::File(why)) => eprintln!("[gaudium] saved prompts: not saved: {why}"),
            Err(Fault::Card(why)) => return Err(why.into()),
        }
        Ok(())
    }

    /// The longest file of a prompt that `prompt` starts like, past `above` rows.
    pub(super) fn find(&self, form: usize, prompt: &[i32], above: u64, tile: u64) -> Result<Option<Saved>> {
        let store = self.stores.get(form).ok_or("no store for this form of positions")?;
        // (a longer context may have saved more rows than these caches hold)
        let fits = |f: &Saved| self.contents.groups(f.rows) <= self.rows.tiles();
        Ok(store.find(prompt, above, tile).filter(fits))
    }

    /// Copies `file` to the live state and the rows below it.
    pub(super) fn restore(&self, session: &mut DagSession, file: Saved, guard: Guard) -> std::result::Result<String, Fault> {
        let (t0, rows) = (Instant::now(), file.rows);
        let body = self.contents.body(rows);
        let path = file.read(body, &mut self.on_card(session, rows, guard))?;
        Ok(moved("restored", rows, body, t0, &path))
    }
}

fn moved(what: &str, rows: u64, body: Body, t0: Instant, path: &Path) -> String {
    let (gib, s) = (body.iter().sum::<u64>() as f64 / (1u64 << 30) as f64, t0.elapsed().as_secs_f64());
    format!("{what} {rows} rows ({gib:.2} GiB in {s:.1} s, {:.2} GiB/s) {} {}", gib / s, if what == "saved" { "to" } else { "from" }, path.display())
}

/// Says that the rows a file brought were read by another build.
pub(super) fn warn_other_build() {
    eprintln!("[gaudium] saved prompts: ANOTHER BUILD of this program read that prompt: this run says nothing about how this build reads prompts");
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

/// The prompts of several lanes on disk, behind their host memory.
struct Shelf {
    stores: Vec<Store>,
    cache: Arc<SharedCache>,
    id: EngineId,
    /// Rows of a tile of the host memory, its bytes and those of its pieces.
    tile: u64,
    tile_bytes: usize,
    pieces: Vec<usize>,
    order: Order,
    /// Bytes of the parts of a state.
    state: Vec<usize>,
    contents: Contents,
    /// Rows between the positions that every load of the model can go on from.
    every: u64,
    max_rows: u64,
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
        SaveAt::Row(n) => n,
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
        self.tile(i).map_or_else(|| self.shelf.state.iter().sum(), |_| self.shelf.tile_bytes)
    }

    // TODO(rusty-bends-overhaul): no byte goes to a file before the checksum of its block held.
    fn load(&mut self, i: usize, out: &mut [u8]) -> std::result::Result<(), String> {
        self.check()?;
        let (block, shelf) = (self.tile(i), self.shelf);
        self.segment.resize(out.len(), 0);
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
            Some(_) => shelf.order.walk(|file, at, n| out[file..file + n].copy_from_slice(&self.segment[at..at + n])),
            None => out.copy_from_slice(&self.segment),
        }
        Ok(())
    }

    fn store(&mut self, i: usize, data: &[u8]) -> std::result::Result<(), String> {
        self.check()?;
        let (block, shelf) = (self.tile(i), self.shelf);
        let lock = || shelf.cache.inner.lock().unwrap_or_else(|e| e.into_inner());
        let mut to = lock().take_block(self.entry, data.len() as u64).ok_or("host memory has no room for it any more")?;
        let segment = to.as_mut_slice();
        match block {
            Some(_) => shelf.order.walk(|file, at, n| segment[at..at + n].copy_from_slice(&data[file..file + n])),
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
    /// The prompt in host memory that goes to disk next: its form, whole tiles, and itself, with the
    /// token ids of the file. Those in `done` are settled.
    fn due(&self, done: &mut HashSet<[u64; 2]>) -> Option<(usize, u64, SavedPrompt)> {
        let prompts = self.cache.inner.lock().unwrap_or_else(|e| e.into_inner()).saved_prompts(self.id);
        prompts.into_iter().find_map(|mut p| {
            let form = form(&p.images, self.stores.len())?;
            let tiles = save_tiles(self.stores[form].save_at()?, &p.states, p.tokens.len() as u64, self.tile, self.every)?;
            p.tokens.truncate((tiles * self.tile) as usize + 1);
            done.insert(name(form, &p.tokens)).then_some((form, tiles, p))
        })
    }

    /// Writes what the lanes save to host memory, until the model is unloaded.
    fn keep_saving(&self) {
        let (mut seen, mut done) = (0, HashSet::new());
        while !self.stop.load(Relaxed) {
            let Some((form, tiles, SavedPrompt { entry, tokens: ids, images: marks, .. })) = self.due(&mut done) else {
                seen = self.cache.wait_change(seen, Duration::from_millis(500));
                continue;
            };
            let (t0, rows, store) = (Instant::now(), tiles * self.tile, &self.stores[form]);
            let body = self.contents.body(rows);
            let not = |why: String| eprintln!("[gaudium] saved prompts: a prompt of {rows} rows is not saved: {why}");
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
                Ok(path) => eprintln!("[gaudium] saved prompts: {}", moved("saved", rows, body, t0, &path)),
                Err(Fault::File(why)) => not(why),
                Err(Fault::Card(why)) => {
                    not(why);
                    // (it may come back to host memory whole)
                    done.remove(&name(form, &ids));
                }
            }
        }
    }

    /// Brings the longest file of a prompt that `prompt` starts like to host memory, when it holds
    /// more than `above` rows.
    // TODO(rusty-bends-overhaul): an entry is one to resume from only behind the last block's
    // checksum.
    fn bring(&self, prompt: &[i32], marks: &[ImageId], above: u64, cancel: &AtomicBool) {
        let Some(store) = form(marks, self.stores.len()).map(|f| &self.stores[f]) else { return };
        // (only a request with a file waits for the one that comes in for another)
        // TODO(rusty-bends-overhaul): a request no file serves never waits for the file of another.
        let Some(file) = store.find(prompt, above, self.tile).filter(|f| f.rows <= self.max_rows) else { return };
        let _one = self.incoming.lock().unwrap_or_else(|e| e.into_inner());
        if cancel.load(Relaxed) || self.stop.load(Relaxed) {
            return;
        }
        let lock = || self.cache.inner.lock().unwrap_or_else(|e| e.into_inner());
        // (the one before may have brought it)
        let there = lock().find(self.id, self.tile, prompt, marks, true, true).map_or(0, |f| f.pos);
        if file.rows <= there {
            return;
        }
        let (t0, rows, other_build) = (Instant::now(), file.rows, file.other_build);
        let (body, tiles, ids) = (self.contents.body(rows), rows / self.tile, &prompt[..rows as usize + 1]);
        let not = |why: String| eprintln!("[gaudium] saved prompts: not restored: {why}");
        let need = [self.tile_bytes as u64, self.state.iter().sum::<usize>() as u64];
        let opened = lock().open_incoming(self.id, self.tile, ids, marks, tiles, need);
        let entry = match opened {
            Ok(entry) => entry,
            Err(why) => return not(format!("{rows} rows on disk: {why}")),
        };
        let mut card = Stream::new(InMemory { shelf: self, entry, ids, marks, tiles, cancel: Some(cancel), segment: Vec::new() });
        let read = file.read(body, &mut card).and_then(|path| {
            // (a file without a state: zeros stand for the one these lanes keep)
            let zeros = vec![0; if self.contents.state.is_empty() { need[1] as usize } else { 0 }];
            card.write(&zeros).map_err(Fault::Card)?;
            Ok(path)
        });
        let mut store = lock();
        match read {
            Ok(path) => {
                eprintln!("[gaudium] saved prompts: {}, to host memory", moved("restored", rows, body, t0, &path));
                if other_build {
                    warn_other_build();
                }
            }
            Err(Fault::File(why) | Fault::Card(why)) => {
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
        let shelf = Arc::new(Shelf::new(stores, Arc::clone(cache), id, rows, state, contents, every)?);
        Self::run(shelf, cfg.save.is_some()).map(Some)
    }

    fn run(shelf: Arc<Shelf>, save: bool) -> Result<Self> {
        let saver = match save {
            true => {
                let shelf = Arc::clone(&shelf);
                Some(std::thread::Builder::new().name("prompt-save".into()).spawn(move || shelf.keep_saving())?)
            }
            false => None,
        };
        Ok(Self { shelf, saver })
    }

    /// Looks for a file of a prompt that `prompt` starts like, longer than the `above` rows a request
    /// has without it (`None`: there can be none).
    pub(super) fn fetch(&self, prompt: Vec<i32>, marks: Vec<ImageId>, above: u64) -> Option<Fetch> {
        form(&marks, self.shelf.stores.len())?;
        let (tx, done) = channel();
        let (cancel, shelf) = (Arc::new(AtomicBool::new(false)), Arc::clone(&self.shelf));
        let gone = Arc::clone(&cancel);
        let wait = Fetching::new(shelf);
        let started = std::thread::Builder::new().name("prompt-fetch".into()).spawn(move || {
            wait.0.bring(&prompt, &marks, above, &gone);
            drop(wait);
            let _ = tx.send(());
        });
        if let Err(e) = started {
            eprintln!("[gaudium] saved prompts: not looked for: {e}");
            return None;
        }
        Some(Fetch { done, cancel })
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
        if let Some(saver) = self.saver.take() {
            let _ = saver.join();
        }
    }
}

impl Shelf {
    /// `rows` and `state`: how a tile of rows and a state lie in host memory.
    // TODO(rusty-bends-overhaul): a file and a segment hold the same runs of rows, so one is the other
    // in another order.
    fn new(stores: Vec<Store>, cache: Arc<SharedCache>, id: EngineId, rows: &RowSet, state: &[(u64, u64)], contents: Contents, every: u64) -> Result<Self> {
        let tile = rows.tile();
        let of_file: Vec<usize> = contents.rows.iter().flat_map(|p| std::iter::repeat_n(p.row_bytes as usize, p.caches.len() * p.heads as usize)).collect();
        if !tile.is_multiple_of(contents.group) || !every.is_multiple_of(contents.group) || rows.runs() != of_file || !contents.drafter.is_empty() {
            return Err(format!("{FLAG_DIR}: the lanes' rows, {tile} a tile, do not fill files of {} rows a group", contents.group).into());
        }
        let state: Vec<usize> = state.iter().map(|r| r.1 as usize).collect();
        if !contents.state.is_empty() && !contents.state.iter().map(|s| s.bytes() as usize).eq(state.iter().copied()) {
            return Err(format!("{FLAG_DIR}: a lane's state is not the one of a file").into());
        }
        Ok(Self {
            stores,
            cache,
            id,
            tile,
            tile_bytes: rows.tile_bytes() as usize,
            pieces: rows.piece_bytes(),
            order: Order { runs: rows.runs(), group: contents.group as usize, groups: (tile / contents.group) as usize },
            state,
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

    #[test]
    fn a_block_has_the_checksum_its_copy_from_the_card_gave_it() {
        use crate::engine::direct_host::{Port, PortCopier};
        use crate::engine::qwen3::host_tier::Copier;
        impl Port for &mut Memory {
            fn read(&mut self, dev: u64, bytes: u64, out: &mut Vec<u8>) -> std::result::Result<(), String> {
                out.extend_from_slice(&self.0[(dev - BASE) as usize..][..bytes as usize]);
                Ok(())
            }
            fn write(&mut self, _: u64, _: &[u8]) -> std::result::Result<(), String> {
                Err("not written here".into())
            }
        }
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
