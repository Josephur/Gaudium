//! `--prompt-store <dir>` and `--prompt-save <last|N>`: prompts already read, kept on disk, off by
//! default.
//!
//! With `--prompt-save` an engine writes what the first rows of a prompt left on the card (the
//! K/V rows and the running state after them) to a private file in the directory
//! `--prompt-store` names. A later process that is sent a prompt that starts the same way copies
//! the file back to the card and reads only the rest. It is meant for tests of long contexts.
//! **A restored prompt skips the code that reads prompts, so it must never be used to qualify a
//! change of that code.**
//!
//! This file knows options and files. What an engine puts in one, and when, is its own part
//! (`engine/direct_prefix.rs`).
//!
//! A file is a header (what the state belongs to, [`Key`], and the token ids it covers), then the
//! state in blocks of at most [`BLOCK`] bytes: first what every load of the target reads, then what
//! only one with the same drafter does. The header and every block carry a CRC-32C, made
//! when they are written and checked before anything read goes to the card. The files together stay
//! under a size limit ([`FLAG_LIMIT`]) and leave [`RESERVE`] bytes of the disk free: the oldest
//! make room for a new one.
use crate::engine::qwen4_ple::{advise, FileAdvice};
use crate::sha256::Sha256;
use std::{
    collections::{BTreeSet, HashMap, HashSet},
    ffi::CString,
    fs::{self, DirBuilder, File, OpenOptions},
    io::{Read, Write},
    os::unix::{
        ffi::OsStrExt,
        fs::{DirBuilderExt, MetadataExt, OpenOptionsExt},
    },
    path::{Path, PathBuf},
    sync::{Mutex, OnceLock},
    time::{Duration, Instant, SystemTime},
};

mod crc;
pub(crate) use crc::crc32c;

pub const FLAG_DIR: &str = "--prompt-store";
pub const FLAG_SAVE: &str = "--prompt-save";
pub const FLAG_LIMIT: &str = "--prompt-store-gb";
pub const FLAG_ANY: &str = "--prompt-store-any-build";
/// The size limit of a directory when none is given.
pub const DEFAULT_LIMIT: u64 = 64 << 30;
/// Bytes of the disk a save always leaves free.
pub const RESERVE: u64 = 5 << 30;
/// Bytes of one block: what the card's pinned staging buffer moves at once. No more of a file
/// than this is ever held in memory.
#[cfg(not(test))]
pub const BLOCK: usize = 8 << 20;
#[cfg(test)]
pub const BLOCK: usize = 32 << 10;
/// Bytes written before they are flushed and dropped from the page cache.
#[cfg(not(test))]
const FLUSH: u64 = 256 << 20;
#[cfg(test)]
const FLUSH: u64 = 2 * BLOCK as u64;
/// How long a drive takes a file before its pace says anything, and the longest a server lets one file
/// take at that pace: a slower drive would be busy with it for as long as chats go on.
const PACE: [Duration; 2] = [Duration::from_secs(10), Duration::from_secs(120)];
/// Age after which an unfinished file belongs to no process that still saves.
const ABANDONED: Duration = Duration::from_secs(24 * 3600);
/// `O_NONBLOCK`: no effect on a regular file.
const NONBLOCK: i32 = 0o4000;
/// Largest note of speeds: twice what a load writes.
const MAX_NOTE: u64 = 4 << 10;
const MAGIC: &[u8; 8] = b"GDPROMPT";
const FORMAT: u64 = 2;
const EXTENSION: &str = "prompt";
/// Largest header taken: 1,048,576 token ids and the key.
const MAX_HEADER: u64 = (4 << 20) + (64 << 10);

/// Where a prompt is saved.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SaveAt {
    /// The last position before its end that the engine can resume from.
    Last,
    /// The last such position at or before this row.
    Row(u64),
}

/// What the options ask for.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Config {
    pub dir: PathBuf,
    /// `None`: saved prompts are restored and none is written.
    pub save: Option<SaveAt>,
    /// Bytes the files of the directory may take together.
    pub limit: u64,
    /// Files another build of this program wrote are taken too.
    pub any_build: bool,
    /// This program ends with its replies, as `--generate` does: a prompt is written right behind its
    /// reply, however long that takes. A server writes while nothing waits for the card.
    pub ends: bool,
}

/// [`Config`] in the frame that opens a worker: the directory (empty: off), where to save, the
/// size limit, and as bits whether files of any build are taken and whether the program ends with its
/// replies.
pub type Frame = (PathBuf, u64, u64, u8);

// TODO(proof #1217): the worker keeps prompts on disk where and as its parent was asked.
pub fn to_frame(cfg: Option<&Config>) -> Frame {
    let Some(cfg) = cfg else { return Frame::default() };
    let save = match cfg.save {
        None => 0,
        Some(SaveAt::Last) => u64::MAX,
        Some(SaveAt::Row(n)) => n,
    };
    (cfg.dir.clone(), save, cfg.limit, u8::from(cfg.any_build) | u8::from(cfg.ends) << 1)
}

pub fn from_frame((dir, save, limit, bits): Frame) -> Option<Config> {
    let save = match save {
        0 => None,
        u64::MAX => Some(SaveAt::Last),
        n => Some(SaveAt::Row(n)),
    };
    (!dir.as_os_str().is_empty()).then_some(Config { dir, save, limit, any_build: bits & 1 != 0, ends: bits & 2 != 0 })
}

/// The front options as they are taken (any order, before the mode).
#[derive(Default, Debug)]
pub struct FrontOptions {
    dir: Option<PathBuf>,
    save: Option<SaveAt>,
    limit: Option<u64>,
    any_build: bool,
}

impl FrontOptions {
    /// Takes one option and its value, if it has one, from `args[1..]`, and returns whether it
    /// took one.
    pub fn take_one(&mut self, args: &mut Vec<String>) -> Result<bool, String> {
        if args.get(1).is_some_and(|a| a == FLAG_ANY) {
            self.any_build = true;
            args.remove(1);
            return Ok(true);
        }
        let Some(name) = args.get(1).filter(|a| [FLAG_DIR, FLAG_SAVE, FLAG_LIMIT].contains(&a.as_str())).cloned() else {
            return Ok(false);
        };
        let value = args.get(2).cloned().ok_or_else(|| format!("{name} needs a value"))?;
        if name == FLAG_DIR {
            let dir = PathBuf::from(&value);
            if !dir.is_absolute() {
                return Err(format!("{FLAG_DIR} needs an absolute directory, got '{value}'"));
            }
            self.dir = Some(dir);
        } else if name == FLAG_LIMIT {
            let gib = value.parse::<f64>().ok().filter(|g| *g > 0.0 && *g <= 1e6);
            self.limit = Some((gib.ok_or_else(|| format!("{FLAG_LIMIT} expects GiB above 0, got '{value}'"))? * (1u64 << 30) as f64) as u64);
        } else {
            self.save = Some(match value.as_str() {
                "last" => SaveAt::Last,
                n => SaveAt::Row(
                    n.parse().ok().filter(|&n| n > 0).ok_or_else(|| format!("{FLAG_SAVE} expects last or a row above 0, got '{value}'"))?,
                ),
            });
        }
        args.drain(1..3);
        Ok(true)
    }

    pub fn finish(self) -> Result<Option<Config>, String> {
        match (self.dir, self.save, self.limit) {
            (Some(dir), save, limit) => Ok(Some(Config { dir, save, limit: limit.unwrap_or(DEFAULT_LIMIT), any_build: self.any_build, ends: false })),
            (None, Some(_), _) => Err(format!("{FLAG_SAVE} needs {FLAG_DIR} <dir>")),
            (None, _, Some(_)) => Err(format!("{FLAG_LIMIT} needs {FLAG_DIR} <dir>")),
            (None, None, None) if self.any_build => Err(format!("{FLAG_ANY} needs {FLAG_DIR} <dir>")),
            (None, None, None) => Ok(None),
        }
    }
}

static CONFIG: OnceLock<Config> = OnceLock::new();

/// Turns saved prompts on for the engines of this process that can use them. Called once from
/// `main`.
pub fn configure(cfg: Config) {
    let _ = CONFIG.set(cfg);
}

/// What `main` configured (`None`: off). An engine reads `EngineConfig::prompt_store`, which this
/// fills.
pub fn config() -> Option<Config> {
    CONFIG.get().cloned()
}

/// Everything besides the token ids that decides the bytes of a saved state, by name. Two loads
/// with equal keys can take each other's files.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Key(pub Vec<(&'static str, String)>);

impl Key {
    fn text(&self) -> String {
        self.0.iter().map(|(name, value)| format!("{name}: {}\n", value.replace('\n', " "))).collect()
    }

    fn id(&self) -> String {
        digest(self.text().as_bytes())
    }

    /// What `other` (the key text of a file) says differently.
    fn differences(&self, other: &str) -> String {
        let theirs: HashMap<&str, &str> = other.lines().filter_map(|l| l.split_once(": ")).collect();
        let text = self.text();
        let parts: Vec<String> = text
            .lines()
            .filter_map(|l| l.split_once(": "))
            .filter(|(name, value)| theirs.get(name) != Some(value))
            .map(|(name, value)| format!("{name} is '{}' in the file and '{value}' here", theirs.get(name).unwrap_or(&"not stated")))
            .collect();
        if parts.is_empty() {
            "it states more than this load knows".into()
        } else {
            parts.join("; ")
        }
    }
}

/// The other side of a save or restore: the card, or a copy of its rows in host memory.
pub trait Card {
    /// Recheck cancellation after the last flush, before atomic publication.
    fn before_publish(&self) -> Result<(), String> { Ok(()) }
    /// The next `bytes` of the state, in the order of the file.
    fn read(&mut self, bytes: usize) -> Result<Vec<u8>, String>;
    fn write(&mut self, data: &[u8]) -> Result<(), String>;
}

/// Why a file was not written or read.
#[derive(Debug, PartialEq, Eq)]
pub enum Fault {
    /// The card failed: so does the request.
    Card(String),
    /// The file did: the request goes on without it.
    File(String),
    /// Reading the prompt again is faster than the rest of the file. The file stays.
    Slow(String),
}

fn file_fault(what: &str, path: &Path) -> impl Fn(std::io::Error) -> Fault {
    let text = format!("{what} {}", path.display());
    move |e| Fault::File(format!("{text}: {e}"))
}

/// Why a file of `all` bytes is not written further, when `took` was needed for its first `done`.
// TODO(proof #1217): no file is given up before `after`, nor one that would be whole within `most`.
fn too_slow([after, most]: [Duration; 2], done: u64, all: u64, took: Duration) -> Option<String> {
    let whole = took.as_secs_f64() * all as f64 / done.max(1) as f64;
    (took >= after && done < all && whole > most.as_secs_f64()).then(|| {
        format!("the drive takes {:.0} MB/s now, and the file of {:.2} GiB would need {whole:.0} s", done as f64 / took.as_secs_f64() / 1e6, gib(all))
    })
}

/// One file is written at a time: two writers would take the same room, and share the drive.
static WRITING: Mutex<()> = Mutex::new(());

/// The directory of saved prompts, for the loads one key describes.
#[derive(Debug)]
pub struct Store {
    /// Most engines resume from rows plus a shifted token. Some re-prime that token on import.
    lookahead: usize,
    dir: PathBuf,
    save: Option<SaveAt>,
    limit: u64,
    /// Bytes of the disk to leave free ([`RESERVE`]).
    reserve: u64,
    /// [`PACE`] (`None`: a file may take as long as it takes).
    pace: Option<[Duration; 2]>,
    /// This program ([`build_id`]).
    build: String,
    any_build: bool,
    key: Key,
    /// What decides the bytes a drafter adds behind the target's (empty: this load has none that
    /// keeps a state).
    drafter: String,
    names: Mutex<Names>,
    #[cfg(test)]
    pub(crate) stall: std::sync::Arc<Mutex<Stall>>,
    /// The same for what is not read from a file: the names and the note of speeds (block 0), and writes.
    #[cfg(test)]
    pub(crate) stall_rest: std::sync::Arc<Mutex<Stall>>,
    /// The time of a test that does not go by the machine's.
    #[cfg(test)]
    pub(crate) time: Option<std::sync::Arc<TestTime>>,
}

/// What the files of a directory are named by, as this program knows it without asking the drive.
#[derive(Debug, Default)]
struct Names {
    /// Complete checked index of a newly opened exact-row store, until its directory changes.
    warm: Option<(SystemTime, Vec<((u64, String), PathBuf)>)>,
    /// The rows and the digest of the ids of each.
    files: HashSet<(u64, String)>,
    /// Files this program wrote: a listing that ran beside one may lack it.
    written: u64,
}

/// Bytes of a state: the target's, and those a drafter adds behind them.
pub type Body = [u64; 2];

fn total(body: Body) -> u64 {
    body[0].saturating_add(body[1])
}

/// A file whose header and token ids match a request.
pub struct Saved {
    path: PathBuf,
    file: File,
    body: Body,
    /// Rows of the prompt its state covers; it may hold one shifted ID as well.
    pub rows: u64,
    /// Another build of this program wrote it.
    pub other_build: bool,
    #[cfg(test)]
    stall: std::sync::Arc<Mutex<Stall>>,
    #[cfg(test)]
    time: Option<std::sync::Arc<TestTime>>,
}

/// A drive of a test: blocks from number `from` on take `each` (block 0: finding the file does too), or
/// with [`Stall::HANGS`] until the test says otherwise.
#[cfg(test)]
#[derive(Debug, Clone, Copy, Default)]
pub(crate) struct Stall {
    pub from: u64,
    pub each: std::time::Duration,
}

#[cfg(test)]
impl Stall {
    pub const HANGS: Duration = Duration::MAX;

    /// Takes its time at `block`; how long that was, where the test has a time of its own.
    fn at(stall: &Mutex<Self>, block: u64, time: Option<&TestTime>) -> Option<Duration> {
        let mut hangs = None;
        loop {
            let Self { from, each } = *stall.lock().unwrap();
            if block >= from && each == Self::HANGS {
                hangs = hangs.or_else(|| time.map(TestTime::hang));
                std::thread::sleep(Duration::from_millis(1));
                continue;
            }
            let each = if block < from { Duration::ZERO } else { each };
            let Some(time) = time else {
                std::thread::sleep(each);
                return None;
            };
            time.pass(each);
            return Some(each);
        }
    }
}

/// The time of a test, which a busy machine does not move: it passes while the drive of the test takes some
/// ([`Stall`]), and for whoever waits, by the length of each look, while a thread hangs in that drive.
#[cfg(test)]
#[derive(Debug)]
pub(crate) struct TestTime {
    start: Instant,
    passed: Mutex<Duration>,
    hanging: std::sync::atomic::AtomicUsize,
}

/// A thread hangs in the drive of a test until this is dropped.
#[cfg(test)]
struct Hangs<'a>(&'a TestTime);

#[cfg(test)]
impl Drop for Hangs<'_> {
    fn drop(&mut self) {
        self.0.hanging.fetch_sub(1, std::sync::atomic::Ordering::SeqCst);
    }
}

#[cfg(test)]
impl TestTime {
    pub fn now(&self) -> Instant {
        self.start + *self.passed.lock().unwrap()
    }

    pub fn pass(&self, time: Duration) {
        *self.passed.lock().unwrap() += time;
    }

    fn hang(&self) -> Hangs<'_> {
        self.hanging.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
        Hangs(self)
    }

    fn hangs(&self) -> bool {
        self.hanging.load(std::sync::atomic::Ordering::SeqCst) > 0
    }

    /// One look of `nap` at something that may change.
    pub fn sleep(&self, nap: Duration) {
        std::thread::sleep(Duration::from_micros(50));
        if self.hangs() {
            self.pass(nap);
        }
    }

    /// The same at what comes from a thread that reads. (All it sent before it hung is here by then.)
    pub fn recv<T>(&self, from: &std::sync::mpsc::Receiver<T>, nap: Duration) -> Result<T, std::sync::mpsc::RecvTimeoutError> {
        use std::sync::mpsc::{RecvTimeoutError, TryRecvError};
        let got = from.recv_timeout(Duration::from_millis(1));
        if !matches!(got, Err(RecvTimeoutError::Timeout)) || !self.hangs() {
            return got;
        }
        from.try_recv().map_err(|e| match e {
            TryRecvError::Disconnected => RecvTimeoutError::Disconnected,
            TryRecvError::Empty => {
                self.pass(nap);
                RecvTimeoutError::Timeout
            }
        })
    }
}

/// Longest wait for the first check of the directory: a drive at rest starts in less.
const ANSWERS: Duration = Duration::from_secs(30);

/// What `ask` returns, or `None` when it takes longer than `most`: its thread is left alone then.
// TODO(proof #1217): the caller waits `most` at the longest.
fn within<T: Send + 'static>(most: Duration, ask: impl FnOnce() -> T + Send + 'static) -> Option<T> {
    let (tx, rx) = std::sync::mpsc::sync_channel(1);
    // (nobody takes an answer that comes too late)
    crate::threads::spawn_os(std::thread::Builder::new().name("prompt-dir".into()), move || drop(tx.send(ask()))).ok()?;
    rx.recv_timeout(most).ok()
}

impl Store {
    /// Opens the directory, and makes it (for its user only) when it is not there. Checked before
    /// the card is opened, by a thread of its own: a drive that does not answer refuses the load.
    pub fn check_dir(cfg: &Config) -> Result<(), String> {
        let own = cfg.clone();
        within(ANSWERS, move || Self::open_dir(&own))
            .unwrap_or_else(|| Err(format!("{FLAG_DIR} {}: the drive has not answered for {} s", cfg.dir.display(), ANSWERS.as_secs())))
    }

    fn open_dir(cfg: &Config) -> Result<(), String> {
        let dir = &cfg.dir;
        let fail = |e: std::io::Error| format!("{FLAG_DIR} {}: {e}", dir.display());
        if !dir.exists() {
            DirBuilder::new().recursive(true).mode(0o700).create(dir).map_err(fail)?;
        }
        let mut unfinished = 0;
        for item in fs::read_dir(dir).map_err(fail)? {
            let item = item.map_err(fail)?;
            // Only our private unfinished regular files are eligible. In particular,
            // never follow a symlink or remove another format's similarly named file.
            let name = item.file_name();
            let Some((pid, suffix)) = name.to_str().and_then(|s| s.strip_prefix(".saving-")).and_then(|s| s.split_once('-')) else { continue };
            if pid.parse::<u32>().is_err() || !(matches!(suffix, "speed" | "check") || suffix.parse::<u64>().is_ok()) {
                continue;
            }
            let Ok(meta) = item.metadata() else { continue };
            if !meta.is_file() || meta.nlink() != 1 || meta.uid() != fs::metadata("/proc/self").map_err(fail)?.uid() { continue; }
            let age = meta.modified().ok().and_then(|t| t.elapsed().ok());
            if age.is_none_or(|a| a < ABANDONED) || fs::remove_file(item.path()).is_err() {
                unfinished += 1;
            }
        }
        if unfinished > 0 {
            eprintln!("[gaudium] saved prompts: {unfinished} unfinished file(s) named .saving-* in {}; delete them if no other process is saving", dir.display());
        }
        if cfg.save.is_some() {
            free_bytes(dir)?;
            let probe = dir.join(format!(".saving-{}-check", std::process::id()));
            private(&probe).map_err(fail)?;
            fs::remove_file(&probe).map_err(fail)?;
        }
        Ok(())
    }

    pub fn new(cfg: &Config, key: Key) -> Self {
        Self { lookahead: 1, dir: cfg.dir.clone(), save: cfg.save, limit: cfg.limit, reserve: RESERVE, pace: (!cfg.ends).then_some(PACE), build: build_id().into(), any_build: cfg.any_build, key, drafter: String::new(), names: Default::default(), #[cfg(test)] stall: Default::default(), #[cfg(test)] stall_rest: Default::default(), #[cfg(test)] time: None }
    }

    fn speed_path(&self) -> PathBuf {
        self.dir.join(format!(".speed-{}", self.key.id()))
    }

    /// The note beside the files on how fast loads with this key read prompts (empty: none).
    // TODO(proof #1217): at most [`MAX_NOTE`] bytes are read, of a file of this user.
    pub fn speeds(&self) -> String {
        #[cfg(test)]
        Stall::at(&self.stall_rest, 0, self.time.as_deref());
        let mut text = String::new();
        let read = own_file(&self.speed_path()).ok().filter(|(_, meta)| meta.len() <= MAX_NOTE);
        match read.map(|(f, _)| f.take(MAX_NOTE).read_to_string(&mut text)) {
            Some(Ok(_)) => text,
            _ => String::new(),
        }
    }

    /// Replaces that note. Without it, or with another, only the choice between a file and reading differs.
    pub fn keep_speeds(&self, text: &str) {
        let temp = Unfinished(self.dir.join(format!(".saving-{}-speed", std::process::id())));
        let _ = fs::remove_file(&temp.0);
        let _ = private(&temp.0).and_then(|mut f| f.write_all(text.as_bytes())).and_then(|()| fs::rename(&temp.0, self.speed_path()));
    }

    /// The store of a load whose drafter keeps a state that `drafter` decides. It takes only files
    /// with that same part; a load without one takes any and leaves that part unread.
    pub fn with_drafter(self, drafter: String) -> Self {
        Self { drafter: drafter.replace('\n', " "), ..self }
    }

    /// Whether [`Self::with_drafter`] named one.
    pub fn has_drafter(&self) -> bool {
        !self.drafter.is_empty()
    }

    /// Use only for images whose shifted state excludes the token following the prefix.
    // TODO(proof #1217): zero lookahead still requires an unread row and checks every stored ID.
    pub(crate) fn exact_rows(self) -> Self {
        Self { lookahead: 0, ..self }
    }

    pub fn save_at(&self) -> Option<SaveAt> {
        self.save
    }

    fn path(&self, ids: &[i32]) -> PathBuf {
        let id = if self.drafter.is_empty() { self.key.id() } else { digest(format!("{}drafter: {}\n", self.key.text(), self.drafter).as_bytes()) };
        self.dir.join(format!("{}-{}-{id}.{EXTENSION}", ids.len().saturating_sub(self.lookahead), ids_digest(ids)))
    }

    /// The files there are, with their rows and the digests of their ids. It asks the drive.
    // TODO(proof #1217): a file this program wrote stays among the names until a listing that
    // began behind it lacks it.
    pub fn list(&self) -> Vec<((u64, String), PathBuf)> {
        let lock = || self.names.lock().unwrap_or_else(|e| e.into_inner());
        #[cfg(test)]
        Stall::at(&self.stall_rest, 0, self.time.as_deref());
        loop {
            let written = lock().written;
            let files: Vec<_> = fs::read_dir(&self.dir).into_iter().flatten().flatten().filter_map(|f| Some((named(&f.path())?, f.path()))).collect();
            let mut names = lock();
            if names.written == written {
                names.files = files.iter().map(|f| f.0.clone()).collect();
                return files;
            }
        }
    }

    /// Whether a file of a prompt that `prompt` starts like, past `above` rows, was there when the files
    /// were last listed. It never asks the drive, which may hang. (The file may be one of another kind of
    /// load, where several share the directory: only [`Self::find`] tells.)
    // TODO(proof #1217): it waits for no thread that asks the drive.
    pub fn may_have(&self, prompt: &[i32], above: u64) -> bool {
        let names = self.names.lock().unwrap_or_else(|e| e.into_inner());
        (self.lookahead..=1).any(|extra| {
            digests(prompt, above, names.files.iter().map(|n| n.0), extra).iter().any(|d| names.files.contains(d))
        })
    }

    /// The longest saved state of a prompt that `prompt` starts like, past `above` rows and at a
    /// multiple of `tile` rows. A file covers `rows` rows and names the prefix and any required shifted ID it
    /// was read with, as the prefix table asks of a position it resumes from. A file with those
    /// ids that another load wrote is refused with a message that says what differs.
    // TODO(proof #1217): a returned file states this load's key and, unless any build is
    // asked for, this build; and its token ids are a
    // prefix of the prompt with at least one row of the prompt left to read.
    pub fn find(&self, prompt: &[i32], above: u64, tile: u64) -> Option<Saved> {
        #[cfg(test)]
        Stall::at(&self.stall, 0, self.time.as_deref());
        let warm = self.names.lock().unwrap_or_else(|e| e.into_inner()).warm.clone();
        let offers = warm.filter(|(stamp, _)| fs::metadata(&self.dir).and_then(|m| m.modified()).ok() == Some(*stamp))
            .map_or_else(|| self.list(), |(_, offers)| offers);
        let rows = || offers.iter().map(|o| o.0.0);
        let matches = digests(prompt, above, rows(), self.lookahead);
        // Legacy files of a zero-lookahead load still require the extra ID in their header.
        let legacy = (self.lookahead == 0).then(|| digests(prompt, above, rows(), 1));
        let mut offers: Vec<_> = offers.into_iter().filter_map(|(key, path)| {
            let extra = if matches.contains(&key) { self.lookahead }
                else if legacy.as_ref().is_some_and(|set| set.contains(&key)) { 1 }
                else { return None };
            Some((key.0, path, extra))
        }).collect();
        offers.sort_by(|a, b| b.cmp(a));
        for (rows, path, extra) in offers {
            if !rows.is_multiple_of(tile.max(1)) {
                eprintln!("[gaudium] saved prompt {} not used: it ends at row {rows}, and this load resumes at multiples of {tile} rows", path.display());
                continue;
            }
            match self.open(&path, &prompt[..rows as usize + extra]) {
                Ok((_, _, build)) if !self.takes(&build) => {
                    eprintln!("[gaudium] saved prompt {} not used: another build of this program wrote it ({build}, this is {}); {FLAG_ANY} takes it", path.display(), self.build)
                }
                Ok((file, body, build)) => return Some(Saved { path, file, body, rows, other_build: build != self.build, #[cfg(test)] stall: std::sync::Arc::clone(&self.stall), #[cfg(test)] time: self.time.clone() }),
                Err(why) => eprintln!("[gaudium] saved prompt {} not used: {why}", path.display()),
            }
        }
        None
    }

    /// Read only the checked store header and application directory. Payload CRCs
    /// still run on import. A partial scan always falls back to normal discovery.
    // TODO(proof #1217): only a stable, complete scan can exclude candidates.
    pub(crate) fn warm_index(self: &std::sync::Arc<Self>, directory_bytes: usize,
        accepts: impl Fn(&[u8], usize, [u8; 32], Body) -> bool + Send + 'static) -> (u64, u64, u64) {
        let store = self.clone();
        let result = within(Duration::from_secs(2), move || {
            let stamp = || fs::metadata(&store.dir).and_then(|m| m.modified()).ok();
            let began = stamp();
            let mut budget = 64u64 << 20;
            let mut checked = Vec::new();
            let mut entries = 0;
            let mut bytes = 0u64;
            let mut complete = true;
            let Ok(files) = fs::read_dir(&store.dir) else { return (0, 0, 0, None) };
            for (i, item) in files.enumerate() {
                if i >= 4096 || budget < MAX_HEADER { complete = false; break; }
                let Ok(item) = item else { complete = false; continue };
                let path = item.path();
                let Some((rows, tag)) = named(&path) else { continue };
                let Ok(meta) = item.metadata() else { complete = false; continue };
                if !meta.is_file() { continue; }
                entries += 1;
                bytes = bytes.saturating_add(meta.len());
                let mut hash = Sha256::new();
                let Ok((mut file, body, build)) = store.open_checked(&path, &mut budget, |tokens| {
                    hash.update(tokens);
                    rows != 0 && rows.checked_mul(4) == Some(tokens.len() as u64)
                        && hash.clone().finalize_hex()[..16] == tag
                }) else { continue };
                if !store.takes(&build) || body[0] <= directory_bytes as u64 || body[1] != 0 { continue; }
                let mut buf = vec![0; directory_bytes];
                if file.read_exact(&mut buf).is_ok() && accepts(&buf, rows as usize, hash.finalize(), body) {
                    checked.push(((rows, tag), path));
                }
            }
            let count = checked.len() as u64;
            let index = began.filter(|_| complete && began == stamp()).map(|time| (time, checked));
            (entries, bytes, count, index)
        });
        let Some((entries, bytes, count, index)) = result else { return (0, 0, 0) };
        let mut names = self.names.lock().unwrap_or_else(|e| e.into_inner());
        if let Some((stamp, files)) = index.filter(|_| names.written == 0) {
            names.files = files.iter().map(|f| f.0.clone()).collect();
            names.warm = Some((stamp, files));
        }
        (entries, bytes, count)
    }

    /// Whether a file `build` wrote may be used.
    fn takes(&self, build: &str) -> bool {
        self.any_build || build == self.build
    }

    /// Opens a file and checks all of it but its blocks. Returns the build that wrote it too.
    fn open(&self, path: &Path, ids: &[i32]) -> Result<(File, Body, String), String> {
        let mut budget = MAX_HEADER;
        self.open_checked(path, &mut budget, |tokens| tokens == id_bytes(ids))
    }

    fn open_checked(&self, path: &Path, budget: &mut u64, accepts: impl FnOnce(&[u8]) -> bool) -> Result<(File, Body, String), String> {
        let why = |e: std::io::Error| e.to_string();
        let (mut f, meta) = own_file(path)?;
        let mut lead = [0; 24];
        f.read_exact(&mut lead).map_err(why)?;
        let word = |i: usize| u64::from_le_bytes(lead[i..i + 8].try_into().unwrap());
        if &lead[..8] != MAGIC || word(8) != FORMAT {
            return Err(format!("it is not a saved prompt of format {FORMAT}"));
        }
        if word(16) > MAX_HEADER {
            return Err("its header is damaged".into());
        }
        *budget = budget.checked_sub(word(16)).ok_or("catalog header budget exhausted")?;
        let mut head = vec![0; word(16) as usize];
        f.read_exact(&mut head).map_err(why)?;
        let mut sum = [0; 4];
        f.read_exact(&mut sum).map_err(why)?;
        if u32::from_le_bytes(sum) != crc32c(crc32c(0, &lead), &head) {
            return Err("its header is damaged (checksum)".into());
        }
        let (target, rest) = head.split_first_chunk::<8>().ok_or("its header is damaged")?;
        let (added, rest) = rest.split_first_chunk::<8>().ok_or("its header is damaged")?;
        let body = [*target, *added].map(u64::from_le_bytes);
        let (build, rest) = rest.split_first_chunk::<BUILD>().ok_or("its header is damaged")?;
        let text = |rest: &'_ [u8]| -> Option<(String, usize)> {
            let (n, rest) = rest.split_first_chunk::<8>()?;
            let n = u64::from_le_bytes(*n) as usize;
            Some((std::str::from_utf8(rest.get(..n)?).ok()?.to_string(), 8 + n))
        };
        let (key, n) = text(rest).ok_or("its header is damaged")?;
        let rest = &rest[n..];
        let (drafter, n) = text(rest).ok_or("its header is damaged")?;
        let tokens = &rest[n..];
        if key != self.key.text() {
            return Err(format!("another kind of load wrote it ({})", self.key.differences(&key)));
        }
        if (self.lookahead == 0 || !self.drafter.is_empty()) && drafter != self.drafter {
            let theirs = if drafter.is_empty() { "no drafter's state" } else { &drafter };
            return Err(format!("this load's drafter needs its own state ({}), and the file holds {theirs}", self.drafter));
        }
        if !accepts(tokens) {
            return Err("it holds another prompt".into());
        }
        // TODO(proof #1217): a checksummed but impossible payload length cannot wrap the file extent.
        let size = (28 + head.len() as u64).checked_add(with_sums(total(body)))
            .ok_or("its payload length overflows")?;
        if meta.len() != size {
            return Err(format!("it has {} bytes and needs {size}", meta.len()));
        }
        Ok((f, body, String::from_utf8_lossy(build).into_owned()))
    }

    /// Whether a state of `body` bytes behind the prompt `ids` can be written: `Ok(false)` when it
    /// is there already (a file this load may not use is replaced), and an error with the numbers when there is no room for it even without
    /// the other files.
    pub fn room(&self, ids: &[i32], body: Body) -> Result<bool, String> {
        // (a load without a drafter may use the file of one that has one)
        let start = format!("{}-{}-", ids.len().saturating_sub(self.lookahead), ids_digest(ids));
        let ours = |path: &PathBuf| path.file_name().and_then(|n| n.to_str()).is_some_and(|n| n.starts_with(&start) && is_name(path));
        let mut there = fs::read_dir(&self.dir).into_iter().flatten().flatten().map(|f| f.path()).filter(ours);
        if there.any(|path| self.open(&path, ids).is_ok_and(|(_, _, build)| self.takes(&build))) {
            return Ok(false);
        }
        self.to_drop(ids, body).map(|_| true)
    }

    /// The oldest files that must go before a state of `body` bytes behind `ids` is written.
    // TODO(proof #1217): without the returned files the new one stays under the size
    // limit and leaves the reserve free; when that cannot be, nothing is returned to drop.
    fn to_drop(&self, ids: &[i32], body: Body) -> Result<Vec<PathBuf>, String> {
        let need = with_sums(total(body)).saturating_add(4 * ids.len() as u64 + (self.key.text().len() + self.drafter.len()) as u64 + 128);
        if need > self.limit {
            return Err(format!("the file needs {:.2} GiB and {FLAG_LIMIT} allows {:.2}", gib(need), gib(self.limit)));
        }
        let mut files = self.files().map_err(|e| format!("{}: {e}", self.dir.display()))?;
        files.sort();
        let free = free_bytes(&self.dir)?;
        let held: u64 = files.iter().map(|f| f.2).sum();
        let short = (held + need).saturating_sub(self.limit).max((need + self.reserve).saturating_sub(free));
        if short > held {
            return Err(format!(
                "{} has {:.2} GiB free and {:.2} in saved prompts, and the file needs {:.2} with {:.2} left free",
                self.dir.display(), gib(free), gib(held), gib(need), gib(self.reserve)
            ));
        }
        let mut gone = 0;
        Ok(files.into_iter().take_while(|f| gone < short && { gone += f.2; true }).map(|f| f.1).collect())
    }

    /// The saved prompts of this user in the directory: when each was written, its path and size.
    fn files(&self) -> std::io::Result<Vec<(SystemTime, PathBuf, u64)>> {
        let own = fs::metadata("/proc/self")?.uid();
        let mut out = Vec::new();
        for item in fs::read_dir(&self.dir)?.flatten() {
            // (another process may delete one meanwhile; a link is not followed)
            let Ok(meta) = item.metadata() else { continue };
            if meta.is_file() && meta.uid() == own && is_name(&item.path()) {
                out.push((meta.modified()?, item.path(), meta.len()));
            }
        }
        Ok(out)
    }

    /// Writes the state of `body` bytes behind the prompt `ids` (including any required shifted ID).
    /// The oldest files are deleted first where they leave no room. The file appears under its name
    /// only when it is whole and on the disk.
    // TODO(proof #1217): a file has its final name only when all of it is on the disk.
    pub fn write(&self, ids: &[i32], body: Body, card: &mut dyn Card) -> Result<PathBuf, Fault> {
        let _one = WRITING.lock().unwrap_or_else(|e| e.into_inner());
        card.before_publish().map_err(Fault::Card)?;
        let path = self.path(ids);
        for old in self.to_drop(ids, body).map_err(Fault::File)? {
            fs::remove_file(&old).map_err(file_fault("delete", &old))?;
            eprintln!("[gaudium] saved prompts: deleted {}, the oldest, to make room", old.display());
        }
        let temp = Unfinished(self.dir.join(format!(".saving-{}-{}", std::process::id(), ids.len())));
        let fault = file_fault("write", &temp.0);
        let mut f = private(&temp.0).map_err(&fault)?;
        let key = self.key.text();
        let mut head = Vec::with_capacity(32 + BUILD + key.len() + self.drafter.len() + 4 * ids.len());
        body.iter().for_each(|n| head.extend_from_slice(&n.to_le_bytes()));
        head.extend_from_slice(self.build.as_bytes());
        for text in [&key, &self.drafter] {
            head.extend_from_slice(&(text.len() as u64).to_le_bytes());
            head.extend_from_slice(text.as_bytes());
        }
        head.extend_from_slice(&id_bytes(ids));
        let mut lead = MAGIC.to_vec();
        lead.extend_from_slice(&FORMAT.to_le_bytes());
        lead.extend_from_slice(&(head.len() as u64).to_le_bytes());
        let sum = crc32c(crc32c(0, &lead), &head);
        for part in [&lead[..], &head, &sum.to_le_bytes()] {
            f.write_all(part).map_err(&fault)?;
        }
        let (mut left, mut dirty, mut took) = (total(body), 0, Duration::ZERO);
        while left > 0 {
            let n = left.min(BLOCK as u64) as usize;
            let data = card.read(n).map_err(Fault::Card)?;
            if data.len() != n {
                return Err(Fault::Card(format!("{} of {n} bytes came from the card", data.len())));
            }
            let sum = crc32c(0, &data);
            // (the drive's own time: the card may send its parts slowly)
            let began = Instant::now();
            #[cfg(test)]
            Stall::at(&self.stall_rest, (total(body) - left) / BLOCK as u64, self.time.as_deref());
            f.write_all(&data).and_then(|()| f.write_all(&sum.to_le_bytes())).map_err(&fault)?;
            left -= n as u64;
            dirty += n as u64;
            let flush = dirty >= FLUSH || left == 0;
            if flush {
                f.sync_all().map_err(&fault)?;
                advise(&f, 0, 0, FileAdvice::DontNeed);
                dirty = 0;
            }
            took += began.elapsed();
            if flush {
                if let Some(why) = self.pace.and_then(|p| too_slow(p, total(body) - left, total(body), took)) {
                    return Err(Fault::Slow(why));
                }
                // (another program may have taken the room there was)
                let free = free_bytes(&self.dir).map_err(Fault::File)?;
                if free < self.reserve {
                    return Err(Fault::File(format!("{} has {:.2} GiB left, less than the {:.2} it leaves free", self.dir.display(), gib(free), gib(self.reserve))));
                }
            }
        }
        // TODO(proof #1217): cancellation observed before publication leaves only an unfinished file, removed on drop.
        card.before_publish().map_err(Fault::Card)?;
        #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
        if crate::panic_guard::memory_is_in_doubt() {
            // (its sums were made of what is in memory, so nothing would tell later)
            return Err(Fault::File("a fault signal may have damaged it".into()));
        }
        fs::rename(&temp.0, &path).map_err(&fault)?;
        let mut names = self.names.lock().unwrap_or_else(|e| e.into_inner());
        names.warm = None;
        names.files.extend(named(&path));
        names.written += 1;
        drop(names);
        File::open(&self.dir).and_then(|d| d.sync_all()).map_err(&fault)?;
        Ok(path)
    }
}

impl Saved {
    /// Exact declared extents for loads that require all parts of the file.
    pub(crate) fn body(&self) -> Body {
        self.body
    }

    /// Copies the state to the card, each block after its checksum. After an error the card holds
    /// a part of it.
    /// `body`: the bytes this load expects, of a drafter only where it has one.
    #[cfg(test)]
    pub fn read(self, body: Body, card: &mut dyn Card) -> Result<PathBuf, Fault> {
        self.blocks(body, &mut |block, _| card.write(&block).map(|()| block).map_err(Fault::Card))
    }

    /// A single target image. The caller must have matched every declared byte.
    // TODO(proof #1217): a streamed image never includes unrequested drafter bytes.
    pub(crate) fn reader(self, bytes: u64) -> Result<VerifiedReader, Fault> {
        if self.body != [bytes, 0] {
            return Err(Fault::File("incompatible streamed prompt extent".into()));
        }
        advise(&self.file, 0, 0, FileAdvice::Sequential);
        Ok(VerifiedReader { saved: self, left: bytes, body_read: 0, failed: false, buf: Vec::new(), at: 0 })
    }

    // TODO(proof #1217): neither the callback nor the streaming reader receives bytes from an unchecked block.
    fn read_block(&self, index: u64, buf: &mut [u8], body_read: &mut u64) -> Result<Duration, Fault> {
        let (mut sum, mut file, began) = ([0; 4], &self.file, Instant::now());
        #[cfg(test)]
        let stalled = Stall::at(&self.stall, index, self.time.as_deref());
        // Count actual body bytes, including partial reads and blocks that fail CRC.
        // File framing and checksum words are outside the snapshot body.
        let mut block = (&mut file).take(buf.len() as u64);
        let read = block.read_exact(buf);
        *body_read += buf.len() as u64 - block.limit();
        read.and_then(|()| file.read_exact(&mut sum)).map_err(file_fault("read", &self.path))?;
        let took = began.elapsed();
        #[cfg(test)]
        let took = stalled.unwrap_or(took);
        if crc32c(0, buf) != u32::from_le_bytes(sum) {
            let _ = fs::remove_file(&self.path);
            return Err(Fault::File(format!("{} is damaged: the checksum of block {index} does not match; it is deleted", self.path.display())));
        }
        Ok(took)
    }

    /// Hands the state on in blocks, each after its checksum and with the time the drive took for it;
    /// `each` returns memory for the next one. The file is read from the drive: its pages leave the
    /// system's memory before the first block and however this ends.
    /// `body`: the bytes this load expects, of a drafter only where it has one.
    // TODO(proof #1217): no byte is handed on before the checksum of its block held, and
    // no byte of another load's drafter is.
    pub fn blocks(self, body: Body, each: &mut dyn FnMut(Vec<u8>, Duration) -> Result<Vec<u8>, Fault>) -> Result<PathBuf, Fault> {
        struct Forget<'a>(&'a File);
        impl Drop for Forget<'_> {
            fn drop(&mut self) {
                advise(self.0, 0, 0, FileAdvice::DontNeed);
            }
        }
        if body[0] != self.body[0] || body[1] > 0 && body[1] != self.body[1] {
            return Err(Fault::File(format!("{} holds a state of another size", self.path.display())));
        }
        drop(Forget(&self.file));
        let forget = Forget(&self.file);
        advise(&self.file, 0, 0, FileAdvice::Sequential);
        let all = total(self.body);
        let mut buf = Vec::new();
        let mut body_read = 0;
        let (mut left, mut seen, mut wanted) = (all, 0, total(body));
        while left > 0 && wanted > 0 {
            let n = left.min(BLOCK as u64) as usize;
            buf.resize(n, 0);
            let took = self.read_block((all - left) / BLOCK as u64, &mut buf, &mut body_read)?;
            let own = wanted.min(n as u64);
            buf.truncate(own as usize);
            buf = each(buf, took)?;
            left -= n as u64;
            seen += n as u64;
            wanted -= own;
            if seen >= FLUSH {
                advise(&self.file, 0, 0, FileAdvice::DontNeed);
                seen = 0;
            }
        }
        drop(forget);
        Ok(self.path)
    }
}

/// At most one checksummed block bridges file and upload frame boundaries.
pub(crate) struct VerifiedReader {
    saved: Saved,
    left: u64,
    body_read: u64,
    failed: bool,
    buf: Vec<u8>,
    at: usize,
}

impl VerifiedReader {
    pub(crate) fn body_read(&self) -> u64 { self.body_read }
    pub(crate) fn failed(&self) -> bool { self.failed }
}

impl Read for VerifiedReader {
    // TODO(proof #1217): the readable suffix always belongs to a complete, verified block.
    fn read(&mut self, dst: &mut [u8]) -> std::io::Result<usize> {
        if dst.is_empty() { return Ok(0); }
        if self.at == self.buf.len() {
            if self.left == 0 { return Ok(0); }
            let done = self.saved.body[0] - self.left;
            if done > 0 && done.is_multiple_of(FLUSH) {
                advise(&self.saved.file, 0, 0, FileAdvice::DontNeed);
            }
            let n = self.left.min(BLOCK as u64) as usize;
            self.buf.resize(n, 0);
            self.at = n;
            if let Err(e) = self.saved.read_block(done / BLOCK as u64, &mut self.buf, &mut self.body_read) {
                self.failed = true;
                self.left = 0;
                return Err(std::io::Error::other(format!("{e:?}")));
            }
            self.left -= n as u64;
            self.at = 0;
        }
        let n = dst.len().min(self.buf.len() - self.at);
        dst[..n].copy_from_slice(&self.buf[self.at..self.at+n]);
        self.at += n;
        Ok(n)
    }
}

impl Drop for VerifiedReader {
    fn drop(&mut self) {
        advise(&self.saved.file, 0, 0, FileAdvice::DontNeed);
    }
}

/// Removes a file that was not finished (a finished one has another name by then).
struct Unfinished(PathBuf);

impl Drop for Unfinished {
    fn drop(&mut self) {
        let _ = fs::remove_file(&self.0);
    }
}

fn gib(bytes: u64) -> f64 {
    bytes as f64 / (1u64 << 30) as f64
}

/// The rows and the digest of the ids of a file that is named as [`Store::path`] names one.
fn named(path: &Path) -> Option<(u64, String)> {
    let parts: Vec<&str> = path.file_name()?.to_str()?.strip_suffix(".prompt")?.split('-').collect();
    let hex = |s: &str| s.len() == 16 && s.bytes().all(|b| b.is_ascii_hexdigit());
    match parts[..] {
        [rows, ids, key] if hex(ids) && hex(key) => Some((rows.parse().ok()?, ids.into())),
        _ => None,
    }
}

fn is_name(path: &Path) -> bool {
    named(path).is_some()
}

/// Characters of [`build_id`].
const BUILD: usize = 16;

/// This program file: its size and checksum.
// TODO(proof #1217): a program that cannot read its file matches no other process.
fn build_id() -> &'static str {
    static ID: OnceLock<String> = OnceLock::new();
    ID.get_or_init(|| {
        let sum = || -> std::io::Result<(u64, u32)> {
            let mut f = File::open("/proc/self/exe")?;
            let (mut buf, mut size, mut crc) = (vec![0; 1 << 20], 0, 0);
            loop {
                match f.read(&mut buf)? {
                    0 => return Ok((size, crc)),
                    n => (size, crc) = (size + n as u64, crc32c(crc, &buf[..n])),
                }
            }
        };
        match sum() {
            Ok((size, crc)) => format!("{:08x}{crc:08x}", size as u32),
            Err(_) => {
                let now = SystemTime::now().duration_since(SystemTime::UNIX_EPOCH).map_or(0, |d| d.as_nanos() as u64);
                format!("{:016x}", now ^ u64::from(std::process::id()) << 48)
            }
        }
    })
}

/// A digest of the kernel files of `dir`, whatever path they were built in.
pub fn kernels_id(dir: &Path) -> Result<String, String> {
    let fail = |e: std::io::Error| format!("{}: {e}", dir.display());
    let mut files = Vec::new();
    for item in fs::read_dir(dir).map_err(fail)? {
        let path = item.map_err(fail)?.path();
        if path.extension().is_some_and(|e| e == "o") {
            files.push(path);
        }
    }
    files.sort();
    let mut all = String::new();
    for path in files {
        let hash = crate::kernel_hash::hash_tpc_elf_normalized(&fs::read(&path).map_err(fail)?);
        all += &format!("{} {hash}\n", path.file_name().unwrap_or_default().to_string_lossy());
    }
    Ok(digest(all.as_bytes()))
}

/// Variables of a Direct engine that change no byte of a saved state: what only measures, the order
/// a decode step launches in, and the host memory a server gives its worker, which differs from one
/// start to the next.
// TODO(proof #1217): a variable is named here only if no saved byte depends on its value.
const UNRELATED: [&str; 7] = [
    "GAUDIUM_NEMO_PREFIX_CHECKPOINTS",
    "GAUDIUM_NEMO_REPLY_BEFORE_SAVE",
    "GAUDIUM_DIRECT_STEP_PROF",
    crate::engine::direct_schedule::STEP_ORDER_ENV,
    crate::engine::direct_trace::ENGINES,
    "GAUDIUM_DIRECT_SOB_AUDIT",
    crate::engine::direct_host::BUDGET,
];

/// The switches of a Direct engine that are set: the environment variables that start with one of
/// `prefixes`, which may change the rounding of a prompt pass (not paths and what only measures).
pub fn switches(prefixes: &[&str]) -> String {
    switches_of(std::env::vars(), prefixes)
}

fn switches_of(vars: impl Iterator<Item = (String, String)>, prefixes: &[&str]) -> String {
    let mut set: Vec<String> = vars
        .filter(|(k, v)| prefixes.iter().any(|p| k.starts_with(p)) && !v.starts_with('/') && !UNRELATED.contains(&k.as_str()))
        .map(|(k, v)| format!("{}={}", &k["GAUDIUM_".len()..], v.trim()))
        .collect();
    set.sort();
    if set.is_empty() { "none".into() } else { set.join(" ") }
}

/// Opens a file of a store to read it. What lies under its name may be anything: a pipe nobody writes to
/// would hold up an ordinary open for ever.
// TODO(proof #1217): only a regular file that this user alone can write is returned, and none
// is waited for.
fn own_file(path: &Path) -> Result<(File, fs::Metadata), String> {
    let why = |e: std::io::Error| e.to_string();
    let f = OpenOptions::new().read(true).custom_flags(NONBLOCK).open(path).map_err(why)?;
    let meta = f.metadata().map_err(why)?;
    let own = fs::metadata("/proc/self").map_err(why)?.uid();
    if !meta.is_file() || meta.uid() != own || meta.mode() & 0o022 != 0 {
        return Err("it is not a file only this user can write".into());
    }
    Ok((f, meta))
}

fn private(path: &Path) -> std::io::Result<File> {
    OpenOptions::new().write(true).create_new(true).mode(0o600).open(path)
}

/// `body` bytes with a checksum behind every block.
fn with_sums(body: u64) -> u64 {
    body.saturating_add(4 * body.div_ceil(BLOCK as u64))
}

fn id_bytes(ids: &[i32]) -> Vec<u8> {
    ids.iter().flat_map(|t| t.to_le_bytes()).collect()
}

/// What files of `rows` rows would be named by if they began like `prompt`, for every one past `above` rows
/// that leaves a row of the prompt to read.
// TODO(proof #1217): each is `(rows, ids_digest(&prompt[..rows + 1]))`, and the prompt is hashed once.
fn digests(prompt: &[i32], above: u64, rows: impl Iterator<Item = u64>, lookahead: usize) -> HashSet<(u64, String)> {
    let rows: BTreeSet<u64> = rows.filter(|r| *r > above && *r < prompt.len() as u64).collect();
    let (mut hash, mut at) = (Sha256::new(), 0);
    let mut upto = |rows: u64| {
        let end = rows as usize + lookahead;
        hash.update(&id_bytes(&prompt[std::mem::replace(&mut at, end)..end]));
        (rows, hash.clone().finalize_hex()[..16].into())
    };
    rows.into_iter().map(&mut upto).collect()
}

fn ids_digest(ids: &[i32]) -> String {
    digest(&id_bytes(ids))
}

/// The first 16 hex digits of a SHA-256.
fn digest(data: &[u8]) -> String {
    let mut h = Sha256::new();
    h.update(data);
    h.finalize_hex()[..16].into()
}

/// Bytes this user may still write in the filesystem of `dir`.
pub(crate) fn free_bytes(dir: &Path) -> Result<u64, String> {
    // `struct statvfs` of 64-bit Linux
    #[repr(C)]
    #[derive(Default)]
    struct Statvfs {
        bsize: u64,
        frsize: u64,
        blocks: u64,
        bfree: u64,
        bavail: u64,
        rest: [u64; 16],
    }
    unsafe extern "C" {
        fn statvfs(path: *const std::ffi::c_char, buf: *mut Statvfs) -> i32;
    }
    let path = CString::new(dir.as_os_str().as_bytes()).map_err(|_| "a directory name with a zero byte")?;
    let mut s = Statvfs::default();
    // SAFETY: the path ends in a zero byte, and the buffer is longer than the C structure.
    if unsafe { statvfs(path.as_ptr(), &mut s) } != 0 {
        return Err(format!("{}: {}", dir.display(), std::io::Error::last_os_error()));
    }
    Ok(s.bavail.saturating_mul(s.frsize))
}

/// What `f` returns, which a hanging drive must not hold up (a test that fails, not one that never ends).
#[cfg(test)]
pub(crate) fn at_once<T: Send + 'static>(f: impl FnOnce() -> T + Send + 'static) -> T {
    let (tx, rx) = std::sync::mpsc::channel();
    std::thread::spawn(move || tx.send(f()));
    rx.recv_timeout(Duration::from_secs(20)).expect("it waits for the drive")
}

/// A store of a test, in a directory of its own, whatever room its disk has.
#[cfg(test)]
pub(crate) fn of_test(dir: &Path, save: Option<SaveAt>) -> (Config, Store) {
    let cfg = Config { dir: dir.into(), save, limit: DEFAULT_LIMIT, any_build: false, ends: false };
    Store::check_dir(&cfg).unwrap();
    let store = Store::new(&cfg, Key(vec![("target", "test".into())])).in_any_room();
    (cfg, store)
}

#[cfg(test)]
impl Store {
    /// For a test, whose disk may be nearly full.
    pub(crate) fn in_any_room(self) -> Self {
        Self { reserve: 0, ..self }
    }

    /// For a test of waits, which must not depend on how busy the machine is. (No save of it is too slow.)
    pub(crate) fn in_test_time(self) -> Self {
        let time = TestTime { start: Instant::now(), passed: Mutex::default(), hanging: Default::default() };
        Self { time: Some(time.into()), pace: None, ..self }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A card whose state is a run of bytes.
    struct Fake {
        state: Vec<u8>,
        at: usize,
    }
    impl Card for Fake {
        fn read(&mut self, bytes: usize) -> Result<Vec<u8>, String> {
            self.at += bytes;
            Ok(self.state[self.at - bytes..self.at].to_vec())
        }
        fn write(&mut self, data: &[u8]) -> Result<(), String> {
            self.state.extend_from_slice(data);
            Ok(())
        }
    }

    fn dir(name: &str) -> PathBuf {
        let d = std::env::temp_dir().join(format!("gaudium-prompt-store-{}-{name}", std::process::id()));
        let _ = fs::remove_dir_all(&d);
        d
    }
    fn key(kv: &str) -> Key {
        Key(vec![("target", "abc".into()), ("K/V", kv.into())])
    }
    fn store(d: &Path, kv: &str) -> Store {
        let cfg = Config { dir: d.into(), save: Some(SaveAt::Last), limit: DEFAULT_LIMIT, any_build: false, ends: false };
        Store::check_dir(&cfg).unwrap();
        // (the disk of the tests may be nearly full)
        Store { reserve: 0, ..Store::new(&cfg, key(kv)) }
    }
    fn restore(s: &Store, prompt: &[i32], body: Body) -> Result<Vec<u8>, Fault> {
        let mut card = Fake { state: vec![], at: 0 };
        s.find(prompt, 0, 4).ok_or(Fault::File("none".into()))?.read(body, &mut card)?;
        Ok(card.state)
    }

    #[test]
    fn exact_rows_reprime_only_the_new_suffix_and_validate_legacy_lookahead() {
        let d = dir("exact-rows");
        let legacy = store(&d, "FP8");
        let exact = store(&d, "FP8").exact_rows();
        let save = |s: &Store, ids: &[i32]| s.write(ids, [8, 0], &mut Fake { state: vec![1; 8], at: 0 }).unwrap();
        let ids = [1, 2, 3, 4, 5];
        save(&legacy, &ids);
        assert_eq!(exact.find(&ids, 0, 4).unwrap().rows, 4);
        assert!(exact.may_have(&ids, 0));
        let branch = [1, 2, 3, 4, 6];
        assert!(exact.find(&branch, 0, 4).is_none());
        save(&exact, &ids[..4]);
        assert!(legacy.find(&branch, 0, 4).is_none());
        assert_eq!(exact.find(&branch, 0, 4).unwrap().rows, 4);
        assert!(exact.find(&branch[..4], 0, 4).is_none());
        assert!(exact.find(&branch, 4, 4).is_none());
        assert!(exact.find(&[1, 2, 3, 7, 6], 0, 4).is_none());
        assert!(store(&d, "BF16").exact_rows().find(&ids, 0, 4).is_none());
        assert!(store(&d, "FP8").exact_rows().with_drafter("other".into()).find(&ids, 0, 4).is_none());
        fs::remove_dir_all(d).unwrap();
    }

    /// A server gives a file up that the drive would take too long for, and leaves nothing of it. A program
    /// that ends behind its reply writes it however long that takes.
    #[test]
    fn a_file_the_drive_takes_too_slowly_is_given_up() {
        let (secs, gib) = (Duration::from_secs, 1u64 << 30);
        assert!(too_slow(PACE, gib / 8, 8 * gib, secs(9)).is_none());
        let why = too_slow(PACE, gib / 4, 8 * gib, secs(11)).unwrap();
        assert_eq!(why, "the drive takes 24 MB/s now, and the file of 8.00 GiB would need 352 s");
        assert!(too_slow(PACE, gib / 4, 2 * gib, secs(11)).is_none());
        assert!(too_slow(PACE, 8 * gib, 8 * gib, secs(400)).is_none());

        let d = dir("pace");
        let ids: Vec<i32> = (0..9).collect();
        let body = [16 * BLOCK as u64, 0];
        let card = || Fake { state: vec![7; body[0] as usize], at: 0 };
        let of = |ends: bool| {
            let s = store(&d, "k");
            *s.stall_rest.lock().unwrap() = Stall { from: 0, each: Duration::from_millis(4) };
            Store { pace: (!ends).then_some([Duration::from_millis(12), Duration::from_millis(30)]), ..s }
        };
        let mut from = card();
        let end = of(false).write(&ids, body, &mut from);
        assert!(matches!(end, Err(Fault::Slow(_))), "{end:?}");
        assert!(from.at < body[0] as usize && fs::read_dir(&d).unwrap().count() == 0, "{} bytes", from.at);
        of(true).write(&ids, body, &mut card()).unwrap();
        assert_eq!(restore(&store(&d, "k"), &ids, body).unwrap(), card().state);
        let ends = |ends| Store::new(&Config { dir: d.clone(), save: Some(SaveAt::Last), limit: DEFAULT_LIMIT, any_build: false, ends }, key("k")).pace;
        assert_eq!([ends(false), ends(true)], [Some(PACE), None]);
        fs::remove_dir_all(&d).unwrap();
    }

    #[test]
    fn a_drive_that_hangs_at_the_first_check_does_not_hold_up_the_start() {
        let (tx, rx) = std::sync::mpsc::channel::<()>();
        let got = at_once(move || (within(Duration::from_millis(20), move || rx.recv().is_ok()), tx));
        assert_eq!(got.0, None);
        assert_eq!(within(Duration::from_secs(20), || 7), Some(7));
    }

    #[test]
    fn a_worker_is_told_the_options_its_parent_took() {
        assert_eq!(from_frame(to_frame(None)), None);
        for (save, any_build, ends) in [(None, false, true), (Some(SaveAt::Last), true, false), (Some(SaveAt::Row(4096)), false, false), (None, true, true)] {
            let cfg = Config { dir: "/prompts".into(), save, limit: 7 << 30, any_build, ends };
            assert_eq!(from_frame(to_frame(Some(&cfg))), Some(cfg));
        }
    }

    #[test]
    fn a_saved_state_comes_back_only_whole_and_to_the_load_and_prompt_it_belongs_to() {
        let d = dir("whole");
        let s = store(&d, "FP8");
        // two whole blocks and a part
        let state: Vec<u8> = (0..2 * BLOCK + 4096).map(|i| (i * 7 + i / BLOCK) as u8).collect();
        let body = [state.len() as u64, 0];
        let prompt: Vec<i32> = (0..40).collect();
        assert_eq!(s.room(&prompt[..33], body), Ok(true));
        let path = s.write(&prompt[..33], body, &mut Fake { state: state.clone(), at: 0 }).unwrap();
        assert_eq!(s.room(&prompt[..33], body), Ok(false));
        assert_eq!(fs::metadata(&path).unwrap().mode() & 0o777, 0o600);
        assert_eq!(fs::metadata(&d).unwrap().mode() & 0o777, 0o700);
        assert_eq!(fs::read_dir(&d).unwrap().count(), 1, "nothing but the file is left");
        assert_eq!(restore(&s, &prompt, body).unwrap(), state);

        // one row of the prompt is always left, and the card may hold more already
        assert!(s.find(&prompt[..33], 0, 4).is_some() && s.find(&prompt[..32], 0, 4).is_none());
        assert!(s.find(&prompt, 31, 4).is_some() && s.find(&prompt, 32, 4).is_none());
        // a load that resumes elsewhere, another prompt, another kind of load, another size
        assert!(s.find(&prompt, 0, 5).is_none());
        let mut other = prompt.clone();
        other[32] = 7;
        assert!(s.find(&other, 0, 4).is_none());
        assert!(store(&d, "BF16").find(&prompt, 0, 4).is_none());
        assert!(matches!(restore(&s, &prompt, [body[0] - 128, 0]), Err(Fault::File(_))));
        let why = store(&d, "BF16").open(&path, &prompt[..33]).unwrap_err();
        assert!(why.contains("K/V is 'FP8' in the file and 'BF16' here") && !why.contains("target"), "{why}");

        // the longest one wins
        s.write(&prompt[..13], body, &mut Fake { state: state.clone(), at: 0 }).unwrap();
        assert_eq!(s.find(&prompt, 0, 4).unwrap().rows, 32);
        assert_eq!(s.find(&prompt[..20], 0, 4).unwrap().rows, 12);
        fs::remove_dir_all(&d).unwrap();
    }

    #[test]
    fn a_load_without_a_drafter_reads_the_targets_part_of_any_file() {
        let d = dir("drafter");
        let (plain, one) = (store(&d, "FP8"), store(&d, "FP8").with_drafter("one".into()));
        let prompt: Vec<i32> = (0..40).collect();
        // the drafter's part starts inside a block
        let body = [BLOCK as u64 + 4096, 2 * BLOCK as u64];
        let state: Vec<u8> = (0..total(body)).map(|i| (i / 4096) as u8 ^ 3).collect();
        let path = one.write(&prompt[..33], body, &mut Fake { state: state.clone(), at: 0 }).unwrap();
        assert_eq!(restore(&one, &prompt, body).unwrap(), state);
        assert_eq!(restore(&plain, &prompt, [body[0], 0]).unwrap(), state[..body[0] as usize]);
        assert_eq!(plain.room(&prompt[..33], [body[0], 0]), Ok(false), "it is there already");
        // another drafter does not, nor one with a state of another size; and it keeps a file of its own
        let two = store(&d, "FP8").with_drafter("two".into());
        assert!(two.find(&prompt, 0, 4).is_none());
        let why = two.open(&path, &prompt[..33]).unwrap_err();
        assert!(why.contains("(two)") && why.contains("holds one"), "{why}");
        assert_eq!(two.room(&prompt[..33], body), Ok(true));
        assert!(matches!(restore(&one, &prompt, [body[0], 4096]), Err(Fault::File(_))));
        // what a load without one wrote serves no drafter
        let bare = plain.write(&prompt[..13], [4096, 0], &mut Fake { state: vec![1; 4096], at: 0 }).unwrap();
        let why = one.open(&bare, &prompt[..13]).unwrap_err();
        assert!(bare != one.path(&prompt[..13]) && why.contains("no drafter's state"), "{why}");
        fs::remove_dir_all(&d).unwrap();
    }

    #[test]
    fn a_pipe_under_the_name_of_a_file_or_note_holds_nobody_up() {
        let d = dir("pipe");
        let s = store(&d, "FP8");
        s.keep_speeds("0 9 5\n");
        assert_eq!(s.speeds(), "0 9 5\n");
        fs::write(s.speed_path(), "0 9 5\n".repeat(1000)).unwrap();
        assert_eq!(s.speeds(), "", "no load writes a note as long");
        fs::remove_file(s.speed_path()).unwrap();
        let prompt: Vec<i32> = (0..40).collect();
        for path in [s.speed_path(), s.path(&prompt[..33])] {
            assert!(std::process::Command::new("mkfifo").args(["-m", "600"]).arg(path).status().unwrap().success());
        }
        assert_eq!(at_once(move || (s.speeds(), s.find(&prompt, 0, 4).is_some())), (String::new(), false));
        fs::remove_dir_all(&d).unwrap();
    }

    #[test]
    fn the_host_budget_step_order_and_reply_timing_are_no_part_of_a_key() {
        let vars = [
            ("GAUDIUM_DIRECT_DIAGONAL", "1"),
            (crate::engine::direct_host::BUDGET, "12345"),
            ("GAUDIUM_DIRECT_STEP_PROF", "/x"),
            (crate::engine::direct_schedule::STEP_ORDER_ENV, "listed"),
            ("GAUDIUM_NEMO_REPLY_BEFORE_SAVE", "0"),
            ("HOME", "2"),
        ];
        let set = switches_of(
            vars.into_iter().map(|(k, v)| (k.into(), v.into())),
            &["GAUDIUM_DIRECT_", "GAUDIUM_NEMO_"],
        );
        assert_eq!(set, "DIRECT_DIAGONAL=1");
    }

    #[test]
    fn one_changed_bit_anywhere_is_found_before_its_block_reaches_the_card() {
        let d = dir("bit");
        let s = store(&d, "FP8");
        let body = [BLOCK as u64 + 512, 0];
        let state = vec![5u8; body[0] as usize];
        let prompt: Vec<i32> = (0..40).collect();
        let path = s.write(&prompt[..33], body, &mut Fake { state, at: 0 }).unwrap();
        let good = fs::read(&path).unwrap();
        let first = good.len() - with_sums(body[0]) as usize;
        // the magic, the key, a token, the first and the last block, the last checksum; and a cut
        for at in [3, 60, first - 6, first + 9, good.len() - 100, good.len() - 1] {
            let mut bad = good.clone();
            bad[at] ^= 16;
            // (a damaged block had the file deleted)
            let _ = fs::remove_file(&path);
            private(&path).unwrap().write_all(&bad).unwrap();
            let mut card = Fake { state: vec![], at: 0 };
            let found = s.find(&prompt, 0, 4);
            assert_eq!(found.is_some(), at >= first, "byte {at}");
            if let Some(f) = found {
                assert!(matches!(f.read(body, &mut card), Err(Fault::File(_))), "byte {at}");
                assert!(card.state.iter().all(|&b| b == 5) && card.state.len() < body[0] as usize, "byte {at}");
            }
        }
        assert!(!path.exists());
        private(&path).unwrap().write_all(&good[..good.len() - 1]).unwrap();
        assert!(s.find(&prompt, 0, 4).is_none());
        fs::remove_dir_all(&d).unwrap();
    }

    #[test]
    fn a_save_that_fails_or_has_no_room_leaves_no_file() {
        struct Broken;
        impl Card for Broken {
            fn read(&mut self, _: usize) -> Result<Vec<u8>, String> {
                Err("gone".into())
            }
            fn write(&mut self, _: &[u8]) -> Result<(), String> {
                Err("gone".into())
            }
        }
        let d = dir("fails");
        let s = store(&d, "FP8");
        assert_eq!(s.write(&[1, 2, 3], [4096, 0], &mut Broken), Err(Fault::Card("gone".into())));
        assert_eq!(fs::read_dir(&d).unwrap().count(), 0);
        let why = s.room(&[1, 2, 3], [1 << 60, 0]).unwrap_err();
        assert!(why.contains("--prompt-store-gb allows 64.00"), "{why}");
        let wide = Store { limit: u64::MAX / 2, ..store(&d, "FP8") };
        let why = wide.room(&[1, 2, 3], [1 << 60, 0]).unwrap_err();
        assert!(why.contains("GiB free") && why.contains("needs 1073"), "{why}");
        // the disk fills while the file is written: no file, and no error of the card
        let state = vec![1u8; 4096];
        let full = Store { reserve: u64::MAX / 2, ..store(&d, "FP8") };
        assert!(full.room(&[1, 2, 3], [4096, 0]).is_err());
        assert!(matches!(full.write(&[1, 2, 3], [4096, 0], &mut Fake { state, at: 0 }), Err(Fault::File(_))));
        assert_eq!(fs::read_dir(&d).unwrap().count(), 0);
        fs::remove_dir_all(&d).unwrap();
    }

    #[test]
    fn the_oldest_files_make_room_and_nothing_else_is_deleted() {
        let d = dir("limit");
        let (n, body) = (4096usize, [4096, 0]);
        let mut s = store(&d, "FP8");
        let prompt = |t: i32| [t; 9];
        let save = |s: &Store, t: i32| s.write(&prompt(t), body, &mut Fake { state: vec![t as u8; n], at: 0 });
        let at = |p: &Path, secs: u64| {
            let f = OpenOptions::new().write(true).open(p).unwrap();
            f.set_modified(SystemTime::UNIX_EPOCH + Duration::from_secs(secs)).unwrap();
        };
        // (the oldest is from a load with another key, as an earlier version leaves them)
        let earlier = store(&d, "FP4");
        let paths: Vec<PathBuf> = (1..=3).map(|t| save(if t == 2 { &earlier } else { &s }, t).unwrap()).collect();
        assert!(s.find(&prompt(2), 0, 4).is_none() && earlier.find(&prompt(2), 0, 4).is_some());
        for (p, secs) in paths.iter().zip([30, 10, 20]) {
            at(p, secs);
        }
        // files that are not the store's, however old
        for name in ["notes.txt", "8-mine.prompt"] {
            fs::write(d.join(name), vec![0; 4096]).unwrap();
            at(&d.join(name), 1);
        }
        let one = fs::metadata(&paths[0]).unwrap().len();
        // room for three and a bit: the oldest goes, then the next
        s.limit = 3 * one + one / 2;
        assert_eq!(s.room(&prompt(4), body), Ok(true));
        assert!(paths.iter().all(|p| p.exists()), "asking deletes nothing");
        save(&s, 4).unwrap();
        assert_eq!(paths.iter().map(|p| p.exists()).collect::<Vec<_>>(), [true, false, true]);
        save(&s, 5).unwrap();
        assert_eq!(paths.iter().map(|p| p.exists()).collect::<Vec<_>>(), [true, false, false]);
        // a state larger than the limit deletes nothing
        assert!(s.room(&prompt(6), [4 * 4096, 0]).is_err());
        assert!(matches!(s.write(&prompt(6), [4 * 4096, 0], &mut Fake { state: vec![0; 4 * n], at: 0 }), Err(Fault::File(_))));
        assert!(paths[0].exists());
        // a disk that cannot keep the reserve free even without them
        s.reserve = u64::MAX / 2;
        assert!(s.room(&prompt(6), body).is_err() && paths[0].exists());
        assert!(d.join("notes.txt").exists() && d.join("8-mine.prompt").exists());
        fs::remove_dir_all(&d).unwrap();
    }

    #[test]
    fn a_prompt_is_known_to_have_no_file_without_asking_the_drive() {
        let d = dir("names");
        let (s, other) = (store(&d, "FP8"), store(&d, "FP8"));
        let prompt: Vec<i32> = (0..400).collect();
        let save = |s: &Store, n: usize| s.write(&prompt[..n], [4096, 0], &mut Fake { state: vec![5; 4096], at: 0 }).unwrap();
        let all: HashSet<_> = [9, 20, 33, 399].map(|n| (n, ids_digest(&prompt[..n as usize + 1]))).into();
        assert_eq!(digests(&prompt, 8, [400, 33, 9, 8, 399, 20, 33].into_iter(), 1), all);
        assert!(!s.may_have(&prompt, 0));
        save(&s, 33);
        assert!(s.may_have(&prompt, 0) && s.may_have(&prompt[..33], 31));
        assert!(!s.may_have(&prompt, 32) && !s.may_have(&prompt[..32], 0) && !s.may_have(&prompt[1..], 0));
        // another process writes and deletes: known once the files are listed again
        let path = save(&other, 65);
        assert!(!s.may_have(&prompt, 32));
        assert_eq!(s.list().len(), 2);
        assert!(s.may_have(&prompt, 32));
        fs::remove_file(path).unwrap();
        assert!(s.may_have(&prompt, 32) && s.find(&prompt, 32, 4).is_none() && !s.may_have(&prompt, 32));
        assert!(s.may_have(&prompt, 0));
        fs::remove_dir_all(&d).unwrap();
    }

    #[test]
    fn streamed_blocks_stop_at_truncation_after_the_header_was_accepted() {
        let d = dir("stream-short");
        let store = store(&d, "FP8");
        let ids = [2, 3, 4];
        let n = BLOCK * 2 + 1;
        let path = store.write(&ids, [n as u64, 0], &mut Fake { state: vec![17; n], at: 0 }).unwrap();
        let mut reader = store.find(&ids, 0, 1).unwrap().reader(n as u64).unwrap();
        let mut buf = vec![0; BLOCK];
        reader.read_exact(&mut buf).unwrap();
        assert!(buf.iter().all(|&x| x == 17));
        let file = OpenOptions::new().write(true).open(path).unwrap();
        file.set_len(file.metadata().unwrap().len() - BLOCK as u64).unwrap();
        buf.fill(42);
        assert!(reader.read(&mut buf).is_err());
        assert!(buf.iter().all(|&x| x == 42));
        assert_eq!(reader.read(&mut buf).unwrap(), 0);
        fs::remove_dir_all(d).unwrap();
    }

    /// In a process of its own, which ends behind the fault.
    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    #[test]
    #[allow(unsafe_code)]
    fn behind_a_fault_of_memory_no_prompt_gets_its_name() {
        const CASE: &str = "GAUDIUM_TEST_PROMPT_BEHIND_A_FAULT";
        let Ok(signal) = std::env::var(CASE) else {
            for signal in ["11", "4"] {
                let run = std::process::Command::new(std::env::current_exe().unwrap())
                    .args(["--exact", std::thread::current().name().unwrap(), "--nocapture"])
                    .env(CASE, signal)
                    .output()
                    .unwrap();
                assert!(String::from_utf8_lossy(&run.stdout).contains("1 passed"), "{signal}: {run:?}");
            }
            return;
        };
        extern "C" {
            fn raise(signal: i32) -> i32;
        }
        crate::signals::install();
        crate::panic_guard::install().unwrap();
        let signal: i32 = signal.parse().unwrap();
        let d = dir(&format!("behind-a-fault-{signal}"));
        let s = store(&d, "BF16");
        s.write(&[1, 2], [32, 0], &mut Fake { state: vec![1; 32], at: 0 }).unwrap();
        // SAFETY: the guard parks the thread.
        std::thread::spawn(move || unsafe { raise(signal) });
        while !crate::signals::term_requested() {
            std::thread::sleep(std::time::Duration::from_millis(1));
        }
        // (a panic of Rattle code damages no memory)
        let written = s.write(&[2, 3], [32, 0], &mut Fake { state: vec![1; 32], at: 0 });
        assert_eq!(written.is_ok(), signal == 4, "{signal}: {written:?}");
        assert_eq!(fs::read_dir(&d).unwrap().count(), if signal == 4 { 2 } else { 1 });
        fs::remove_dir_all(d).unwrap();
    }

    #[test]
    fn cancelled_last_block_cannot_publish_a_file() {
        struct Stop(bool);
        impl Card for Stop {
            fn read(&mut self, n: usize) -> Result<Vec<u8>, String> {
                self.0 = true;
                Ok(vec![0; n])
            }
            fn before_publish(&self) -> Result<(), String> {
                if self.0 { Err("cancelled".into()) } else { Ok(()) }
            }
            fn write(&mut self, _: &[u8]) -> Result<(), String> { unreachable!() }
        }
        let d = dir("cancel-publish");
        let s = store(&d, "BF16");
        let result = s.write(&[2, 3], [32, 0], &mut Stop(false));
        assert_eq!(result, Err(Fault::Card("cancelled".into())));
        assert_eq!(fs::read_dir(&d).unwrap().count(), 0);
        fs::remove_dir_all(d).unwrap();
    }

    #[test]
    fn a_checksummed_overflowing_extent_is_a_miss() {
        let d = dir("overflow");
        let s = store(&d, "FP8");
        let ids = [2, 3, 4];
        let path = s.write(&ids, [8, 0], &mut Fake { state: vec![0; 8], at: 0 }).unwrap();
        let mut file = fs::read(&path).unwrap();
        let end = 24 + u64::from_le_bytes(file[16..24].try_into().unwrap()) as usize;
        file[24..32].copy_from_slice(&u64::MAX.to_le_bytes());
        let sum = crc32c(0, &file[..end]);
        file[end..end + 4].copy_from_slice(&sum.to_le_bytes());
        fs::write(&path, file).unwrap();
        assert!(s.find(&ids, 0, 1).is_none());
        fs::remove_dir_all(d).unwrap();
    }

    #[test]
    fn a_damaged_file_is_written_again() {
        let d = dir("again");
        let s = store(&d, "FP8");
        let prompt: Vec<i32> = (0..40).collect();
        let save = |s: &Store| s.write(&prompt[..33], [4096, 0], &mut Fake { state: vec![5; 4096], at: 0 }).unwrap();
        let path = save(&s);
        assert!(!s.find(&prompt, 0, 4).unwrap().other_build);
        let good = fs::read(&path).unwrap();
        // in the header, and in the state
        for at in [40, good.len() - 100] {
            let mut bad = good.clone();
            bad[at] ^= 1;
            fs::write(&path, &bad).unwrap();
            assert!(restore(&s, &prompt, [4096, 0]).is_err());
            assert_eq!(s.room(&prompt[..33], [4096, 0]), Ok(true), "byte {at}");
            assert_eq!(save(&s), path);
            assert_eq!(restore(&s, &prompt, [4096, 0]).unwrap(), [5; 4096]);
        }
        // what a killed save left is never read, and goes after a day
        let left = d.join(".saving-1-33");
        fs::write(&left, &good[..100]).unwrap();
        let cfg = Config { dir: d.clone(), save: None, limit: DEFAULT_LIMIT, any_build: false, ends: false };
        Store::check_dir(&cfg).unwrap();
        assert!(left.exists());
        OpenOptions::new().write(true).open(&left).unwrap().set_modified(SystemTime::now() - 2 * ABANDONED).unwrap();
        Store::check_dir(&cfg).unwrap();
        assert!(!left.exists() && path.exists());
        fs::remove_dir_all(&d).unwrap();
    }

    #[test]
    fn a_file_of_another_build_is_taken_only_when_asked_for() {
        let d = dir("build");
        let old = store(&d, "FP8");
        let new = |any_build| Store { build: "0123456789abcdef".into(), any_build, ..store(&d, "FP8") };
        let prompt: Vec<i32> = (0..40).collect();
        let save = |s: &Store, rows: usize, v: u8| s.write(&prompt[..rows + 1], [4096, 0], &mut Fake { state: vec![v; 4096], at: 0 }).unwrap();
        save(&old, 32, 1);
        // skipped, also when the file is the longest and this build has a shorter one
        assert!(new(false).find(&prompt, 0, 4).is_none());
        save(&new(false), 12, 2);
        let found = new(false).find(&prompt, 0, 4).unwrap();
        assert_eq!((found.rows, found.other_build), (12, false));
        // taken when asked for, and named as another build's
        let found = new(true).find(&prompt, 0, 4).unwrap();
        assert_eq!((found.rows, found.other_build), (32, true));
        assert_eq!(restore(&new(true), &prompt, [4096, 0]).unwrap(), [1; 4096]);
        assert_eq!(new(true).room(&prompt[..33], [4096, 0]), Ok(false));
        // a build that may not use it writes its own in its place
        assert_eq!(new(false).room(&prompt[..33], [4096, 0]), Ok(true));
        save(&new(false), 32, 3);
        assert_eq!(restore(&new(false), &prompt, [4096, 0]).unwrap(), [3; 4096]);
        assert_eq!(fs::read_dir(&d).unwrap().count(), 2);
        assert!(old.find(&prompt, 0, 4).is_none());
        fs::remove_dir_all(&d).unwrap();
    }

    #[test]
    fn both_checksums_are_crc32c() {
        let data: Vec<u8> = (0..1000u32).map(|i| (i * 31) as u8).collect();
        assert_eq!(crc32c(0, b"123456789"), 0xE306_9283);
        assert_eq!(crc::crc32c_bytes(0, b"123456789"), 0xE306_9283);
        for n in [0, 1, 7, 8, 9, 999] {
            assert_eq!(crc32c(crc32c(0, &data[..n]), &data[n..]), crc::crc32c_bytes(0, &data));
        }
    }

    #[test]
    fn options_are_off_unless_given_and_checked() {
        let take = |a: &[&str]| {
            let mut args: Vec<String> = ["gaudium"].iter().chain(a).map(|s| s.to_string()).collect();
            let mut f = FrontOptions::default();
            while f.take_one(&mut args)? {}
            f.finish().map(|c| (c, args.len()))
        };
        assert_eq!(take(&["--serve", FLAG_DIR, "/x"]), Ok((None, 4)));
        assert_eq!(take(&[FLAG_DIR, "/x"]), Ok((Some(Config { dir: "/x".into(), save: None, limit: DEFAULT_LIMIT, any_build: false, ends: false }), 1)));
        assert_eq!(take(&[FLAG_SAVE, "last", FLAG_DIR, "/x"]).unwrap().0.unwrap().save, Some(SaveAt::Last));
        assert_eq!(take(&[FLAG_DIR, "/x", FLAG_SAVE, "4096"]).unwrap().0.unwrap().save, Some(SaveAt::Row(4096)));
        assert_eq!(take(&[FLAG_DIR, "/x", FLAG_LIMIT, "1.5"]).unwrap().0.unwrap().limit, 3 << 29);
        assert!(take(&[FLAG_ANY, FLAG_DIR, "/x"]).unwrap().0.unwrap().any_build);
        for bad in [&[FLAG_DIR][..], &[FLAG_ANY], &[FLAG_LIMIT, "9"], &[FLAG_DIR, "/x", FLAG_LIMIT, "0"], &[FLAG_DIR, "/x", FLAG_LIMIT, "all"], &[FLAG_DIR, "x"], &[FLAG_SAVE, "last"], &[FLAG_DIR, "/x", FLAG_SAVE, "0"], &[FLAG_DIR, "/x", FLAG_SAVE, "end"]] {
            assert!(take(bad).is_err(), "{bad:?}");
        }
    }
}
