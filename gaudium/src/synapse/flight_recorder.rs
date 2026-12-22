//! `--flight-recorder <file>`: a host-side record of the card's progress inside each launch.
//!
//! An opt-in diagnostic, off by default. While the device is open, one engine thread maps the
//! compute sync manager's object block a second time, **read-only** (the driver call the runtime
//! uses for its own mapping), and polls the objects the runtime's compute pools use: the per-engine
//! signal counters of each launch's signal set, the completion-queue slots and the long launch
//! counters. Every value change is written as a 16-byte record into a ring inside a file-backed
//! shared mapping, so what the card was doing survives a kill, a crash or a hang of the process.
//! The thread never writes to the device and makes no runtime call; it sleeps between passes so
//! that it does not hold a host core.
//!
//! It starts when the device is opened (`HpuDevice::open_gaudi2`) and is stopped and joined when
//! the device is closed, after the streams are drained and before any device memory is freed or
//! the device released. A process that opens the device more than once (a server that parks and
//! loads again, or switches models) keeps one file: each later session continues the same ring
//! and its clock, and starts with a [`MARK_SESSION`] record.
//!
//! File format (little-endian; `tools/flight_recorder.py` reads it, `docs/flight-recorder.md`
//! describes it): a [`HEADER_BYTES`]-byte header ([`Header`]), then a ring of 16-byte records
//! ([`Record`]). The n-th record written is in ring slot `fr_rec_slot(n, capacity)`; the header's
//! `count` is the number written so far, so the ring holds the last `min(count, capacity)`.
//!
//! The bounds of every read and write (which objects of the mapped block may be read, the ring's
//! capacity and slots, record offsets in the file) are verified in `verified/flight_recorder.bend`.
//! Which objects are worth reading, how often, and how a change becomes a record are telemetry
//! that decides nothing else, and stay here with tests.

use std::ffi::{c_char, c_int, c_void, CString};
use std::fs::OpenOptions;
use std::os::unix::io::AsRawFd;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, OnceLock};
use std::thread::JoinHandle;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use crate::verified as v;

/// The command-line flag naming the record file.
pub const FLAG: &str = "--flight-recorder";
/// Microseconds the thread sleeps between two polling passes.
pub const SLEEP_FLAG: &str = "--flight-recorder-sleep-us";
/// Size of the record ring in MiB.
pub const MIB_FLAG: &str = "--flight-recorder-mib";

/// Default sleep between passes (microseconds).
pub const DEFAULT_SLEEP_US: u32 = 200;
/// Default ring size (MiB): about 16.7 million records.
pub const DEFAULT_MIB: u64 = 256;
/// Largest sleep accepted (one second).
pub const MAX_SLEEP_US: u32 = 1_000_000;
/// Largest ring accepted (MiB).
pub const MAX_MIB: u64 = 16_384;

/// File magic, format version, header and record sizes.
pub const MAGIC: [u8; 8] = *b"GDMFLREC";
pub const VERSION: u32 = 1;
pub const HEADER_BYTES: u64 = 4096;
pub const RECORD_BYTES: u64 = 16;

/// Header `state`: mapping the device block; polling; stopped in order; gave up (see `note`).
/// A file whose state stays `STATE_POLLING` with `t_end_ns == 0` after its process is gone was
/// not stopped in order: the process was killed, crashed, or the device was never closed.
pub const STATE_STARTING: u32 = 1;
pub const STATE_POLLING: u32 = 2;
pub const STATE_STOPPED: u32 = 3;
pub const STATE_GAVE_UP: u32 = 4;

/// Record kinds, in the upper bits of [`Record::sm`] (the low byte is the sync manager).
pub const KIND_CHANGE: u16 = 0x0000;
pub const KIND_INITIAL: u16 = 0x8000;
pub const KIND_MARK: u16 = 0x4000;
/// Mark records (one of each about every [`MARK_NS`]): `obj` says what `val` holds.
pub const MARK_PASSES: u16 = 0;
pub const MARK_LONGEST_READ_NS: u16 = 1;
pub const MARK_HOT: u16 = 2;
pub const MARK_READ_NS: u16 = 3;
/// Written once at the start of every device session; `val` is the session number (0 first).
pub const MARK_SESSION: u16 = 4;

/// The compute sync manager's object block (vendor register map: `mmDCORE3_SYNC_MNGR_OBJS_BASE`).
pub const SYNC_MANAGER: u16 = 3;
pub const SM3_OBJS_BASE: u64 = 0x1000_007F_FC70_0000;
/// Bytes per sync object.
pub const OBJ_WORD: u64 = 4;
/// The count a sync object holds: bits 14:0 (the rest are flags of a write).
pub const COUNT_MASK: u32 = 0x7FFF;
/// Objects followed, `[lo, hi)`: the compute completion-queue slots and long launch counters
/// (1024..1920), the 16 signal sets of 128 per-engine counters and the completion queues'
/// watchdog objects (2048..4111). The runtime's stock pool layout, as measured on the card.
pub const POOLS: [(u16, u16); 2] = [(1024, 1920), (2048, 4111)];

/// An object stays hot (read every pass) this long after its last change.
const HOT_NS: u64 = 100_000_000;
/// Objects of the rest read per pass, round robin.
const COLD_QUOTA: u32 = 24;
/// Header refresh (heartbeat, totals) and stop check interval.
const HOUSEKEEP_NS: u64 = 1_000_000;
/// Interval of the mark records.
pub const MARK_NS: u64 = 10_000_000;

/// The record file header (first [`HEADER_BYTES`] bytes of the file). Times are nanoseconds
/// since the recorder's start (`t0_unix_ns`, wall clock) on the monotonic clock.
#[repr(C)]
pub struct Header {
    pub magic: [u8; 8],
    pub version: u32,
    pub header_bytes: u32,
    pub record_bytes: u32,
    pub state: u32,
    pub capacity: u64,
    /// Records written so far; the ring holds the last `min(count, capacity)`.
    pub count: u64,
    pub t0_unix_ns: u64,
    /// Refreshed about every millisecond while polling.
    pub t_heartbeat_ns: u64,
    /// 0 until the thread stopped in order.
    pub t_end_ns: u64,
    pub passes: u64,
    pub reads: u64,
    /// CPU time of the recorder thread.
    pub cpu_ns: u64,
    /// Longest reading part of one pass (sleep excluded).
    pub max_read_ns: u64,
    pub pid: u32,
    /// The current (or last) device session, 0 for the first.
    pub session: u32,
    pub sleep_us: u32,
    pub hot_ms: u32,
    pub cold_quota: u32,
    pub objects: u32,
    pub block_addr: u64,
    pub block_bytes: u32,
    pub sync_manager: u32,
    pub note: [u8; 256],
}

/// One record: a value change (or an initial value, or a mark) at `t_ns`.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Record {
    pub t_ns: u64,
    pub sm: u16,
    pub obj: u16,
    pub val: u32,
}

const _: () = assert!(std::mem::size_of::<Header>() as u64 <= HEADER_BYTES);
const _: () = assert!(std::mem::size_of::<Record>() as u64 == RECORD_BYTES);
const _: () = assert!(std::mem::align_of::<Record>() as u64 <= RECORD_BYTES);
// `fr_rec_aligned` keeps records aligned only when the header is a whole number of records
const _: () = assert!(HEADER_BYTES % RECORD_BYTES == 0);
// `plan_offsets` checks `OBJ_WORD` bytes per object; `DeviceBlock::read` reads a `u32`
const _: () = assert!(OBJ_WORD == std::mem::size_of::<u32>() as u64);

/// What the flags asked for.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Config {
    pub path: PathBuf,
    pub sleep_us: u32,
    pub mib: u64,
}

/// The front options as they are taken (any order, before the mode).
#[derive(Default, Debug)]
pub struct FrontOptions {
    path: Option<PathBuf>,
    sleep_us: Option<u32>,
    mib: Option<u64>,
}

impl FrontOptions {
    /// Takes one recorder option and its value from `args[1..]` (right after the program name),
    /// and returns whether it took one. Later arguments are never looked at, so a prompt or a
    /// value that reads like the flag stays data.
    pub fn take_one(&mut self, args: &mut Vec<String>) -> Result<bool, String> {
        let Some(name) = args.get(1).cloned() else {
            return Ok(false);
        };
        if name != FLAG && name != SLEEP_FLAG && name != MIB_FLAG {
            return Ok(false);
        }
        let Some(value) = args.get(2).cloned() else {
            return Err(format!("{name} needs a value"));
        };
        match name.as_str() {
            FLAG => {
                if value.is_empty() || value.starts_with("--") {
                    return Err(format!("{FLAG} needs a file name, got '{value}'"));
                }
                self.path = Some(PathBuf::from(value));
            }
            SLEEP_FLAG => {
                let us: u32 = value
                    .parse()
                    .map_err(|_| format!("{SLEEP_FLAG} expects microseconds, got '{value}'"))?;
                if us > MAX_SLEEP_US {
                    return Err(format!("{SLEEP_FLAG} {us}: at most {MAX_SLEEP_US}"));
                }
                self.sleep_us = Some(us);
            }
            _ => {
                let mib: u64 = value
                    .parse()
                    .map_err(|_| format!("{MIB_FLAG} expects a whole number of MiB, got '{value}'"))?;
                if mib == 0 || mib > MAX_MIB {
                    return Err(format!("{MIB_FLAG} {mib}: from 1 to {MAX_MIB}"));
                }
                self.mib = Some(mib);
            }
        }
        args.drain(1..3);
        Ok(true)
    }

    /// The configuration, or `None` when the recorder was not asked for. A knob without the file
    /// is refused.
    pub fn finish(self) -> Result<Option<Config>, String> {
        match self.path {
            None if self.sleep_us.is_some() || self.mib.is_some() => Err(format!(
                "{SLEEP_FLAG} and {MIB_FLAG} need {FLAG} <file>"
            )),
            None => Ok(None),
            Some(path) => Ok(Some(Config {
                path,
                sleep_us: self.sleep_us.unwrap_or(DEFAULT_SLEEP_US),
                mib: self.mib.unwrap_or(DEFAULT_MIB),
            })),
        }
    }
}

static CONFIG: OnceLock<Config> = OnceLock::new();
static SESSIONS: AtomicU32 = AtomicU32::new(0);
/// The record file and its clock between two device sessions (a later session continues it).
static PARKED: Mutex<Option<(RecordFile, Instant)>> = Mutex::new(None);

/// Turns the recorder on for every device this process opens. Called once from `main`.
pub fn configure(cfg: Config) {
    eprintln!(
        "[gaudium] flight recorder on ({FLAG}): {} ({} MiB ring, {} us between passes)",
        cfg.path.display(),
        cfg.mib,
        cfg.sleep_us
    );
    let _ = CONFIG.set(cfg);
}

/// The front options that give a child engine process (a `--vision-suite` row) the recorder this
/// process was configured with, writing to `path`; empty when the recorder is off.
pub fn child_options(path: &Path) -> Vec<String> {
    match CONFIG.get() {
        None => Vec::new(),
        Some(c) => vec![
            FLAG.into(),
            path.display().to_string(),
            SLEEP_FLAG.into(),
            c.sleep_us.to_string(),
            MIB_FLAG.into(),
            c.mib.to_string(),
        ],
    }
}

/// The objects followed, in poll order.
pub fn pool_objects() -> Vec<u16> {
    POOLS.iter().flat_map(|&(lo, hi)| lo..hi).collect()
}

/// Byte offsets of `objs` in a mapped block of `block_bytes` bytes, or the first object that does
/// not lie inside it.
pub fn plan_offsets(objs: &[u16], block_bytes: u64) -> Result<Vec<usize>, u16> {
    objs.iter()
        .map(|&o| {
            if v::fr_obj_readable(o as u64, OBJ_WORD, block_bytes) {
                Ok(v::fr_obj_offset(o as u64, OBJ_WORD) as usize)
            } else {
                Err(o)
            }
        })
        .collect()
}

/// Is `link` (a `/proc/self/fd` target) the card's compute device file `/dev/accel/accel<N>`?
pub fn is_accel_device(link: &str) -> bool {
    link.strip_prefix("/dev/accel/accel")
        .is_some_and(|n| !n.is_empty() && n.bytes().all(|b| b.is_ascii_digit()))
}

/// The open file descriptor of the card's device file, if exactly one is open.
pub(crate) fn find_device_fd() -> Option<c_int> {
    let mut found = None;
    for e in std::fs::read_dir("/proc/self/fd").ok()?.flatten() {
        let Ok(target) = std::fs::read_link(e.path()) else {
            continue;
        };
        if is_accel_device(&target.to_string_lossy()) {
            let fd: c_int = e.file_name().to_string_lossy().parse().ok()?;
            if found.is_some() {
                return None;
            }
            found = Some(fd);
        }
    }
    found
}

// ---- the record file ----

/// The record file, mapped read-write and shared.
struct RecordFile {
    base: *mut u8,
    bytes: usize,
    capacity: u64,
    count: u64,
}

// SAFETY: the mapping is owned by one recorder; the opening thread hands it to the polling
// thread and takes it back after the join, never both at once.
unsafe impl Send for RecordFile {}

impl RecordFile {
    fn create(path: &Path, mib: u64, sleep_us: u32) -> Result<Self, String> {
        let region = mib << 20;
        let capacity = v::fr_rec_capacity(region, RECORD_BYTES);
        if !v::fr_ring_usable(capacity) {
            return Err(format!("a {mib} MiB ring holds no record"));
        }
        let bytes = v::fr_file_bytes(HEADER_BYTES, region);
        let f = OpenOptions::new()
            .read(true)
            .write(true)
            .create(true)
            .truncate(true)
            .open(path)
            .map_err(|e| format!("create {}: {e}", path.display()))?;
        f.set_len(bytes).map_err(|e| format!("size {}: {e}", path.display()))?;
        // Reserve the storage now: a store into a sparse page the filesystem cannot back would
        // kill the process with SIGBUS (with launches possibly queued) instead of failing here.
        // SAFETY: a valid descriptor of the file just sized.
        let rc = unsafe { posix_fallocate(f.as_raw_fd(), 0, bytes as i64) };
        if rc != 0 {
            drop(f);
            let _ = std::fs::remove_file(path);
            return Err(format!(
                "reserve {} bytes for {}: {}",
                bytes,
                path.display(),
                std::io::Error::from_raw_os_error(rc)
            ));
        }
        // SAFETY: a new shared mapping of a file just sized to `bytes`.
        let p = unsafe {
            mmap(
                std::ptr::null_mut(),
                bytes as usize,
                PROT_READ | PROT_WRITE,
                MAP_SHARED,
                f.as_raw_fd(),
                0,
            )
        };
        if p == MAP_FAILED {
            return Err(format!("map {}: {}", path.display(), std::io::Error::last_os_error()));
        }
        let rf = Self {
            base: p as *mut u8,
            bytes: bytes as usize,
            capacity,
            count: 0,
        };
        let h = rf.header();
        // SAFETY: the header lies at the start of the mapping (size asserted above).
        unsafe {
            (*h).magic = MAGIC;
            (*h).version = VERSION;
            (*h).header_bytes = HEADER_BYTES as u32;
            (*h).record_bytes = RECORD_BYTES as u32;
            (*h).capacity = capacity;
            (*h).t0_unix_ns = SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .map(|d| d.as_nanos() as u64)
                .unwrap_or(0);
            (*h).pid = std::process::id();
            (*h).sleep_us = sleep_us;
            (*h).hot_ms = (HOT_NS / 1_000_000) as u32;
            (*h).cold_quota = COLD_QUOTA;
            (*h).sync_manager = SYNC_MANAGER as u32;
        }
        rf.set_state(STATE_STARTING);
        Ok(rf)
    }

    fn header(&self) -> *mut Header {
        self.base as *mut Header
    }

    fn set_state(&self, s: u32) {
        // SAFETY: header field inside the mapping; volatile so a reader of the file sees it.
        unsafe { std::ptr::addr_of_mut!((*self.header()).state).write_volatile(s) }
    }

    fn set_u64(&self, field: impl FnOnce(*mut Header) -> *mut u64, x: u64) {
        // SAFETY: `field` projects to a field of the header inside the mapping.
        unsafe { field(self.header()).write_volatile(x) }
    }

    /// Opens device session `session`: not stopped any more, and a session mark.
    fn begin_session(&self, session: u32) {
        // SAFETY: header fields inside the mapping.
        unsafe {
            std::ptr::addr_of_mut!((*self.header()).session).write_volatile(session);
            std::ptr::addr_of_mut!((*self.header()).t_end_ns).write_volatile(0);
        }
        self.note("");
        self.set_state(STATE_STARTING);
    }

    fn get_u64(&self, field: impl FnOnce(*mut Header) -> *mut u64) -> u64 {
        // SAFETY: `field` projects to a field of the header inside the mapping.
        unsafe { field(self.header()).read_volatile() }
    }

    fn sync(&self) {
        // SAFETY: the mapping made in `create`.
        unsafe { msync(self.base as *mut c_void, self.bytes, MS_ASYNC) };
    }

    fn note(&self, text: &str) {
        let mut buf = [0u8; 256];
        let b = text.as_bytes();
        let n = b.len().min(buf.len() - 1);
        buf[..n].copy_from_slice(&b[..n]);
        // SAFETY: header field inside the mapping.
        unsafe { std::ptr::addr_of_mut!((*self.header()).note).write_volatile(buf) }
    }

    /// Appends one record to the ring.
    #[inline]
    fn put(&mut self, t_ns: u64, sm: u16, obj: u16, val: u32) {
        let slot = v::fr_rec_slot(self.count, self.capacity);
        let off = v::fr_rec_offset(HEADER_BYTES, slot, RECORD_BYTES) as usize;
        // SAFETY: `fr_rec_inside` and `fr_slot_within` (verified) keep the 16 bytes at `off`
        // inside the `fr_file_bytes(HEADER_BYTES, region)` bytes mapped; `off` is a multiple of
        // 16 from a page-aligned base, so the record is aligned.
        unsafe {
            (self.base.add(off) as *mut Record).write_volatile(Record { t_ns, sm, obj, val });
        }
        self.count += 1;
        // the count is published after the record it covers
        // SAFETY: an aligned u64 of the header inside the mapping.
        unsafe { AtomicU64::from_ptr(std::ptr::addr_of_mut!((*self.header()).count)) }
            .store(self.count, Ordering::Release);
    }
}

impl Drop for RecordFile {
    fn drop(&mut self) {
        // SAFETY: the mapping made in `create`.
        unsafe {
            msync(self.base as *mut c_void, self.bytes, MS_ASYNC);
            munmap(self.base as *mut c_void, self.bytes);
        }
    }
}

// ---- the device block ----

/// The sync-object block, mapped read-only.
struct DeviceBlock {
    base: *const u8,
    bytes: usize,
}

// SAFETY: a read-only mapping owned by one recorder (see `RecordFile`).
unsafe impl Send for DeviceBlock {}

impl DeviceBlock {
    /// Maps the block a second time, read-only, through the driver library the runtime loaded.
    fn map(fd: c_int) -> Result<(Self, u64), String> {
        let lib = CString::new("libhl-thunk.so").unwrap();
        // SAFETY: RTLD_NOLOAD only returns the copy the runtime already loaded; nothing new runs.
        let h = unsafe { dlopen(lib.as_ptr(), RTLD_NOW | RTLD_NOLOAD) };
        if h.is_null() {
            return Err("the driver library is not loaded".into());
        }
        let sym = CString::new("hlthunk_get_hw_block").unwrap();
        // SAFETY: valid handle and symbol name.
        let f = unsafe { dlsym(h, sym.as_ptr()) };
        if f.is_null() {
            // SAFETY: matches the dlopen above (a reference count only).
            unsafe { dlclose(h) };
            return Err("hlthunk_get_hw_block not found".into());
        }
        // SAFETY: the driver library's documented signature.
        let get_block: GetHwBlock = unsafe { std::mem::transmute(f) };
        let (mut size, mut handle) = (0u32, 0u64);
        // SAFETY: valid output pointers; the call asks the driver for a mapping handle only.
        let st = unsafe { get_block(fd, SM3_OBJS_BASE, &mut size, &mut handle) };
        // SAFETY: matches the dlopen above.
        unsafe { dlclose(h) };
        if st != 0 {
            return Err(format!("no mapping handle for the sync-object block (status {st})"));
        }
        // SAFETY: a read-only shared mapping of the block the driver handed out.
        let p = unsafe {
            mmap(
                std::ptr::null_mut(),
                size as usize,
                PROT_READ,
                MAP_SHARED,
                fd,
                handle as i64,
            )
        };
        if p == MAP_FAILED {
            return Err(format!("map the sync-object block: {}", std::io::Error::last_os_error()));
        }
        Ok((
            Self {
                base: p as *const u8,
                bytes: size as usize,
            },
            size as u64,
        ))
    }

    #[inline]
    fn read(&self, off: usize) -> u32 {
        // SAFETY: `off` comes from `plan_offsets`, which keeps the whole word inside the mapped
        // `bytes` (`fr_obj_within`); objects are 4-byte aligned.
        unsafe { (self.base.add(off) as *const u32).read_volatile() }
    }
}

impl Drop for DeviceBlock {
    fn drop(&mut self) {
        // SAFETY: the mapping made in `map`.
        unsafe { munmap(self.base as *mut c_void, self.bytes) };
    }
}

// ---- the recorder ----

/// A running recorder, owned by the open device.
pub struct FlightRecorder {
    stop: Arc<AtomicBool>,
    thread: Option<JoinHandle<(RecordFile, DeviceBlock, Stats)>>,
    path: PathBuf,
    t0: Instant,
    session: u32,
}

/// Keeps the record file for the next device session of this process.
fn park(rf: RecordFile, t0: Instant) {
    if let Ok(mut p) = PARKED.lock() {
        *p = Some((rf, t0));
    }
}

/// Totals over every session of the file (as in its header), and this session's share.
#[derive(Default, Clone, Copy)]
struct Stats {
    passes: u64,
    reads: u64,
    max_read_ns: u64,
    cpu_ns: u64,
    t_end_ns: u64,
    session_passes: u64,
    session_reads: u64,
    session_cpu_ns: u64,
    session_ns: u64,
}

/// Starts the recorder for a device just opened, when `--flight-recorder` was given. Runs on the
/// thread that opened the device, after the runtime has made its own mappings. Any failure is
/// logged and leaves the engine running without a recorder.
pub fn start_for_device() -> Option<FlightRecorder> {
    let cfg = CONFIG.get()?;
    let session = SESSIONS.fetch_add(1, Ordering::Relaxed);
    let path = cfg.path.clone();
    let parked = PARKED.lock().ok().and_then(|mut p| p.take());
    let (rf, t0) = match parked {
        Some(p) => p,
        None => match RecordFile::create(&path, cfg.mib, cfg.sleep_us) {
            Ok(f) => (f, Instant::now()),
            Err(e) => {
                eprintln!("[gaudium] flight recorder off: {e}");
                return None;
            }
        },
    };
    rf.begin_session(session);
    let give_up = |rf: RecordFile, why: String| {
        rf.note(&format!("gave up: {why}"));
        rf.set_state(STATE_GAVE_UP);
        eprintln!("[gaudium] flight recorder gave up: {why} ({})", path.display());
        park(rf, t0);
        None
    };
    let Some(fd) = find_device_fd() else {
        return give_up(rf, "no single open device file".into());
    };
    let (block, block_bytes) = match DeviceBlock::map(fd) {
        Ok(b) => b,
        Err(e) => return give_up(rf, e),
    };
    let objs = pool_objects();
    let offsets = match plan_offsets(&objs, block_bytes) {
        Ok(o) => o,
        Err(o) => {
            return give_up(
                rf,
                format!("object {o} is not inside the {block_bytes}-byte block"),
            )
        }
    };
    // SAFETY: header fields inside the mapping.
    unsafe {
        (*rf.header()).block_addr = SM3_OBJS_BASE;
        (*rf.header()).block_bytes = block_bytes as u32;
        (*rf.header()).objects = objs.len() as u32;
    }
    let stop = Arc::new(AtomicBool::new(false));
    let stop2 = Arc::clone(&stop);
    let sleep = Duration::from_micros(cfg.sleep_us as u64);
    let spawned = std::thread::Builder::new()
        .name("gdm-flightrec".into())
        .spawn(move || poll(rf, block, objs, offsets, sleep, stop2, t0, session));
    match spawned {
        Ok(t) => {
            eprintln!(
                "[gaudium] flight recorder: {} (sync manager {SYNC_MANAGER}, {} objects, block {block_bytes} bytes read-only)",
                path.display(),
                POOLS.iter().map(|(lo, hi)| (hi - lo) as u32).sum::<u32>()
            );
            Some(FlightRecorder {
                stop,
                thread: Some(t),
                path,
                t0,
                session,
            })
        }
        Err(e) => {
            eprintln!("[gaudium] flight recorder off: cannot start its thread: {e}");
            None
        }
    }
}

impl FlightRecorder {
    /// Stops the thread, waits for it, unmaps the device block and marks the file stopped in
    /// order. Called before the device memory is freed and the device released.
    pub fn stop(mut self) {
        self.stop.store(true, Ordering::Release);
        let Some(t) = self.thread.take() else { return };
        match t.join() {
            Ok((rf, block, st)) => {
                drop(block);
                rf.set_u64(|h| unsafe { std::ptr::addr_of_mut!((*h).passes) }, st.passes);
                rf.set_u64(|h| unsafe { std::ptr::addr_of_mut!((*h).reads) }, st.reads);
                rf.set_u64(|h| unsafe { std::ptr::addr_of_mut!((*h).cpu_ns) }, st.cpu_ns);
                rf.set_u64(|h| unsafe { std::ptr::addr_of_mut!((*h).max_read_ns) }, st.max_read_ns);
                rf.set_u64(|h| unsafe { std::ptr::addr_of_mut!((*h).t_end_ns) }, st.t_end_ns.max(1));
                rf.note("stopped in order at the device close");
                rf.set_state(STATE_STOPPED);
                rf.sync();
                let secs = st.session_ns as f64 / 1e9;
                eprintln!(
                    "[gaudium] flight recorder stopped (session {}): {} records in the file ({} overwritten); this session {secs:.1} s, {} passes, {} reads, thread CPU {:.2} s ({:.1} % of a core) -> {}",
                    self.session,
                    rf.count,
                    rf.count.saturating_sub(rf.capacity),
                    st.session_passes,
                    st.session_reads,
                    st.session_cpu_ns as f64 / 1e9,
                    if secs > 0.0 { 100.0 * st.session_cpu_ns as f64 / 1e9 / secs } else { 0.0 },
                    self.path.display()
                );
                park(rf, self.t0);
            }
            Err(_) => eprintln!("[gaudium] flight recorder thread panicked"),
        }
    }
}

impl Drop for FlightRecorder {
    fn drop(&mut self) {
        if self.thread.is_some() {
            self.stop.store(true, Ordering::Release);
            if let Some(t) = self.thread.take() {
                let _ = t.join();
            }
        }
    }
}

/// Hot/cold scheduling of the objects: an object that changed is read every pass for
/// [`HOT_NS`]; the rest are read [`COLD_QUOTA`] per pass, round robin.
struct Schedule {
    hot: Vec<u32>,
    is_hot: Vec<bool>,
    last_change: Vec<u64>,
    cold_cur: usize,
}

impl Schedule {
    fn new(n: usize) -> Self {
        Self {
            hot: Vec::new(),
            is_hot: vec![false; n],
            last_change: vec![0; n],
            cold_cur: 0,
        }
    }

    fn changed(&mut self, i: usize, t: u64) {
        self.last_change[i] = t;
        if !self.is_hot[i] {
            self.is_hot[i] = true;
            self.hot.push(i as u32);
        }
    }

    /// The next `quota` cold objects (hot ones are skipped, and counted against the quota).
    fn next_cold(&mut self, quota: u32) -> impl Iterator<Item = usize> + '_ {
        let n = self.is_hot.len();
        (0..quota).filter_map(move |_| {
            let i = self.cold_cur;
            self.cold_cur = if i + 1 == n { 0 } else { i + 1 };
            (!self.is_hot[i]).then_some(i)
        })
    }

    /// Drops the objects that have not changed for [`HOT_NS`].
    fn cool(&mut self, t: u64) {
        let (is_hot, last) = (&mut self.is_hot, &self.last_change);
        self.hot.retain(|&i| {
            let keep = t.saturating_sub(last[i as usize]) <= HOT_NS;
            if !keep {
                is_hot[i as usize] = false;
            }
            keep
        });
    }
}

fn poll(
    mut rf: RecordFile,
    block: DeviceBlock,
    objs: Vec<u16>,
    offsets: Vec<usize>,
    sleep: Duration,
    stop: Arc<AtomicBool>,
    t0: Instant,
    session: u32,
) -> (RecordFile, DeviceBlock, Stats) {
    block_signals();
    // a short timer slack, so a sleep between passes lasts about what was asked
    // SAFETY: PR_SET_TIMERSLACK for the calling thread only.
    unsafe { prctl(PR_SET_TIMERSLACK, 1000 as std::ffi::c_ulong) };
    let now = || t0.elapsed().as_nanos() as u64;
    let sm = SYNC_MANAGER;
    let n = objs.len();
    let t_start = now();
    rf.put(t_start, KIND_MARK, MARK_SESSION, session);
    let mut last = vec![0u32; n];
    for i in 0..n {
        last[i] = block.read(offsets[i]);
        if last[i] != 0 {
            rf.put(t_start, KIND_INITIAL | sm, objs[i], last[i]);
        }
    }
    rf.set_state(STATE_POLLING);
    let mut sched = Schedule::new(n);
    let mut cold: Vec<usize> = Vec::with_capacity(COLD_QUOTA as usize);
    // the launch waterfall from the signal sets' counters (left to the NIC core when it records)
    let sets: Option<Vec<[usize; 3]>> = (0..super::waterfall::SETS)
        .map(|s| {
            let o = super::waterfall::set_objects(s);
            let at = |obj: u16| objs.iter().position(|&x| x == obj);
            Some([at(o[0])?, at(o[1])?, at(o[2])?])
        })
        .collect();
    let mut tracker = super::waterfall::HostTracker::new();
    super::waterfall::set_source(false, sets.is_some());
    // totals carry on from the sessions before; the thread CPU clock starts at this thread
    let mut st = Stats {
        passes: rf.get_u64(|h| unsafe { std::ptr::addr_of_mut!((*h).passes) }),
        reads: rf.get_u64(|h| unsafe { std::ptr::addr_of_mut!((*h).reads) }),
        max_read_ns: rf.get_u64(|h| unsafe { std::ptr::addr_of_mut!((*h).max_read_ns) }),
        ..Stats::default()
    };
    let cpu_before = rf.get_u64(|h| unsafe { std::ptr::addr_of_mut!((*h).cpu_ns) });
    let (mut t_house, mut t_mark) = (0u64, 0u64);
    let (mut mark_passes, mut mark_longest, mut mark_read) = (0u64, 0u64, 0u64);
    let check = |i: usize, rf: &mut RecordFile, sched: &mut Schedule, last: &mut [u32]| {
        let x = block.read(offsets[i]);
        if x != last[i] {
            let t = now();
            last[i] = x;
            rf.put(t, KIND_CHANGE | sm, objs[i], x);
            sched.changed(i, t);
        }
    };
    loop {
        let ta = now();
        // objects made hot during this pass are read from the next pass on
        let nh = sched.hot.len();
        for a in 0..nh {
            let i = sched.hot[a] as usize;
            check(i, &mut rf, &mut sched, &mut last);
        }
        let mut reads = nh as u64;
        cold.clear();
        cold.extend(sched.next_cold(COLD_QUOTA));
        for &i in &cold {
            check(i, &mut rf, &mut sched, &mut last);
            reads += 1;
        }
        let tb = now();
        if let (Some(sets), false) = (&sets, super::waterfall::nic_active()) {
            let mut frames = Vec::new();
            for (s, ix) in sets.iter().enumerate() {
                let c = |i: usize| u64::from(last[ix[i]] & COUNT_MASK);
                if let Some(f) = tracker.sample(s, c(0), c(1), c(2), tb) {
                    frames.push(f);
                }
            }
            if !frames.is_empty() {
                super::waterfall::add(frames, st.passes + 1, 0);
            }
        }
        let read_ns = tb - ta;
        st.passes += 1;
        st.reads += reads;
        st.session_passes += 1;
        st.session_reads += reads;
        st.max_read_ns = st.max_read_ns.max(read_ns);
        mark_passes += 1;
        mark_longest = mark_longest.max(read_ns);
        mark_read += read_ns;
        if tb - t_house >= HOUSEKEEP_NS {
            t_house = tb;
            sched.cool(tb);
            st.session_cpu_ns = thread_cpu_ns();
            st.cpu_ns = cpu_before + st.session_cpu_ns;
            rf.set_u64(|h| unsafe { std::ptr::addr_of_mut!((*h).t_heartbeat_ns) }, tb);
            rf.set_u64(|h| unsafe { std::ptr::addr_of_mut!((*h).passes) }, st.passes);
            rf.set_u64(|h| unsafe { std::ptr::addr_of_mut!((*h).reads) }, st.reads);
            rf.set_u64(|h| unsafe { std::ptr::addr_of_mut!((*h).cpu_ns) }, st.cpu_ns);
            rf.set_u64(|h| unsafe { std::ptr::addr_of_mut!((*h).max_read_ns) }, st.max_read_ns);
            if tb - t_mark >= MARK_NS {
                let c = |x: u64| x.min(u32::MAX as u64) as u32;
                rf.put(tb, KIND_MARK, MARK_PASSES, c(mark_passes));
                rf.put(tb, KIND_MARK, MARK_LONGEST_READ_NS, c(mark_longest));
                rf.put(tb, KIND_MARK, MARK_HOT, c(sched.hot.len() as u64));
                rf.put(tb, KIND_MARK, MARK_READ_NS, c(mark_read));
                (mark_passes, mark_longest, mark_read) = (0, 0, 0);
                t_mark = tb;
            }
            if stop.load(Ordering::Acquire) {
                break;
            }
        }
        if !sleep.is_zero() {
            std::thread::sleep(sleep);
        }
    }
    super::waterfall::set_source(false, false);
    st.session_cpu_ns = thread_cpu_ns();
    st.cpu_ns = cpu_before + st.session_cpu_ns;
    st.t_end_ns = now();
    st.session_ns = st.t_end_ns - t_start;
    (rf, block, st)
}

/// The recorder thread takes no signal: they stay with the engine's threads.
fn block_signals() {
    let mut set = [0u64; 16];
    // SAFETY: a full signal set for the calling thread's mask.
    unsafe {
        sigfillset(set.as_mut_ptr() as *mut c_void);
        pthread_sigmask(SIG_BLOCK, set.as_ptr() as *const c_void, std::ptr::null_mut());
    }
}

/// CPU time the calling thread has used, in nanoseconds (0 if the clock cannot be read).
pub(crate) fn thread_cpu_ns() -> u64 {
    let mut ts = [0i64; 2];
    // SAFETY: a timespec-sized output for the calling thread's CPU clock.
    if unsafe { clock_gettime(CLOCK_THREAD_CPUTIME_ID, ts.as_mut_ptr() as *mut c_void) } != 0 {
        return 0;
    }
    ts[0] as u64 * 1_000_000_000 + ts[1] as u64
}

// ---- C library ----

type GetHwBlock = unsafe extern "C" fn(c_int, u64, *mut u32, *mut u64) -> c_int;

const RTLD_NOW: c_int = 2;
const RTLD_NOLOAD: c_int = 4;
const PROT_READ: c_int = 1;
const PROT_WRITE: c_int = 2;
const MAP_SHARED: c_int = 1;
const MAP_FAILED: *mut c_void = !0usize as *mut c_void;
const MS_ASYNC: c_int = 1;
const SIG_BLOCK: c_int = 0;
const PR_SET_TIMERSLACK: c_int = 29;
const CLOCK_THREAD_CPUTIME_ID: c_int = 3;

unsafe extern "C" {
    fn dlopen(filename: *const c_char, flags: c_int) -> *mut c_void;
    fn dlsym(handle: *mut c_void, symbol: *const c_char) -> *mut c_void;
    fn dlclose(handle: *mut c_void) -> c_int;
    fn mmap(addr: *mut c_void, len: usize, prot: c_int, flags: c_int, fd: c_int, off: i64) -> *mut c_void;
    fn munmap(addr: *mut c_void, len: usize) -> c_int;
    fn msync(addr: *mut c_void, len: usize, flags: c_int) -> c_int;
    fn posix_fallocate(fd: c_int, offset: i64, len: i64) -> c_int;
    fn sigfillset(set: *mut c_void) -> c_int;
    fn pthread_sigmask(how: c_int, set: *const c_void, old: *mut c_void) -> c_int;
    fn prctl(option: c_int, ...) -> c_int;
    fn clock_gettime(clk: c_int, ts: *mut c_void) -> c_int;
}

#[cfg(test)]
mod tests {
    use super::*;

    fn v(a: &[&str]) -> Vec<String> {
        a.iter().map(|s| s.to_string()).collect()
    }

    fn take_all(args: &mut Vec<String>) -> Result<Option<Config>, String> {
        let mut o = FrontOptions::default();
        while o.take_one(args)? {}
        o.finish()
    }

    #[test]
    fn flags_are_taken_from_the_front_in_any_order() {
        let mut a = v(&["gaudium", MIB_FLAG, "64", FLAG, "/x/fr.bin", SLEEP_FLAG, "0", "--serve"]);
        let c = take_all(&mut a).unwrap().unwrap();
        assert_eq!(a, v(&["gaudium", "--serve"]));
        assert_eq!(c, Config { path: "/x/fr.bin".into(), sleep_us: 0, mib: 64 });
    }

    #[test]
    fn defaults_and_absence() {
        let mut a = v(&["gaudium", FLAG, "fr.bin", "--generate"]);
        let c = take_all(&mut a).unwrap().unwrap();
        assert_eq!((c.sleep_us, c.mib), (DEFAULT_SLEEP_US, DEFAULT_MIB));
        assert_eq!((DEFAULT_SLEEP_US, DEFAULT_MIB), (200, 256));
        let mut b = v(&["gaudium", "--generate", "--prompt", FLAG]);
        assert_eq!(take_all(&mut b).unwrap(), None);
        assert_eq!(b, v(&["gaudium", "--generate", "--prompt", FLAG]));
    }

    #[test]
    fn bad_values_are_refused() {
        for bad in [
            v(&["gaudium", FLAG]),
            v(&["gaudium", FLAG, "--serve"]),
            v(&["gaudium", SLEEP_FLAG, "x", FLAG, "f"]),
            v(&["gaudium", SLEEP_FLAG, "1000001", FLAG, "f"]),
            v(&["gaudium", MIB_FLAG, "0", FLAG, "f"]),
            v(&["gaudium", MIB_FLAG, "16385", FLAG, "f"]),
            v(&["gaudium", SLEEP_FLAG, "10", "--serve"]),
        ] {
            let mut a = bad.clone();
            assert!(take_all(&mut a).is_err(), "{bad:?}");
        }
    }

    #[test]
    fn device_file_names() {
        assert!(is_accel_device("/dev/accel/accel0"));
        assert!(is_accel_device("/dev/accel/accel12"));
        assert!(!is_accel_device("/dev/accel/accel_controlD0"));
        assert!(!is_accel_device("/dev/accel/accel"));
        assert!(!is_accel_device("/dev/null"));
    }

    #[test]
    fn plan_reads_only_inside_the_block() {
        let objs = pool_objects();
        assert_eq!(objs.len(), 896 + 2063);
        // the driver's block on the card: 81920 bytes
        let off = plan_offsets(&objs, 81920).unwrap();
        assert_eq!(off[0], 1024 * 4);
        assert_eq!(*off.last().unwrap(), 4110 * 4);
        // a block one byte short of the last object's word is refused at that object
        assert_eq!(plan_offsets(&objs, 4110 * 4 + 3), Err(4110));
        assert_eq!(plan_offsets(&objs, 4110 * 4 + 4).map(|o| o.len()), Ok(objs.len()));
    }

    #[test]
    fn ring_wraps_inside_the_file() {
        let dir = std::env::temp_dir().join(format!("gdm-fr-test-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("ring.bin");
        let mut rf = RecordFile::create(&path, 1, 0).unwrap();
        let cap = rf.capacity;
        assert_eq!(cap, (1 << 20) / 16);
        for i in 0..cap + 5 {
            rf.put(i, KIND_CHANGE | 3, (i % 4096) as u16, i as u32);
        }
        rf.set_state(STATE_STOPPED);
        drop(rf);
        let b = std::fs::read(&path).unwrap();
        assert_eq!(b.len() as u64, HEADER_BYTES + (1 << 20));
        assert_eq!(&b[..8], &MAGIC);
        let u64_at = |o: usize| u64::from_le_bytes(b[o..o + 8].try_into().unwrap());
        assert_eq!(u64_at(24), cap); // capacity
        assert_eq!(u64_at(32), cap + 5); // count
        // slot 0 holds record number cap (the ring wrapped), slot 5 the oldest one kept
        assert_eq!(u64_at(4096), cap);
        assert_eq!(u64_at(4096 + 5 * 16), 5);
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn a_later_session_continues_the_file() {
        let dir = std::env::temp_dir().join(format!("gdm-fr-sess-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("s.bin");
        let mut rf = RecordFile::create(&path, 1, 200).unwrap();
        rf.begin_session(0);
        rf.put(5, KIND_MARK, MARK_SESSION, 0);
        rf.set_u64(|h| unsafe { std::ptr::addr_of_mut!((*h).t_end_ns) }, 9);
        rf.set_state(STATE_STOPPED);
        rf.begin_session(1);
        rf.put(10, KIND_MARK, MARK_SESSION, 1);
        // SAFETY: header of the mapping just made
        let (state, session, t_end, count) = unsafe {
            let h = rf.header();
            ((*h).state, (*h).session, (*h).t_end_ns, (*h).count)
        };
        assert_eq!((state, session, t_end, count), (STATE_STARTING, 1, 0, 2));
        drop(rf);
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn header_layout() {
        // the analyser reads these offsets
        let h = std::mem::MaybeUninit::<Header>::uninit();
        let base = h.as_ptr() as usize;
        let off = |p: *const u8| p as usize - base;
        unsafe {
            let p = h.as_ptr();
            assert_eq!(off(std::ptr::addr_of!((*p).state) as *const u8), 20);
            assert_eq!(off(std::ptr::addr_of!((*p).capacity) as *const u8), 24);
            assert_eq!(off(std::ptr::addr_of!((*p).count) as *const u8), 32);
            assert_eq!(off(std::ptr::addr_of!((*p).max_read_ns) as *const u8), 88);
            assert_eq!(off(std::ptr::addr_of!((*p).pid) as *const u8), 96);
            assert_eq!(off(std::ptr::addr_of!((*p).block_addr) as *const u8), 120);
            assert_eq!(off(std::ptr::addr_of!((*p).note) as *const u8), 136);
        }
        assert_eq!(std::mem::size_of::<Header>(), 392);
    }

    #[test]
    fn schedule_hot_and_cold() {
        let mut s = Schedule::new(5);
        assert_eq!(s.next_cold(3).collect::<Vec<_>>(), vec![0, 1, 2]);
        s.changed(3, 10);
        // hot objects are skipped by the cold sweep and count against its quota
        assert_eq!(s.next_cold(3).collect::<Vec<_>>(), vec![4, 0]);
        assert_eq!(s.hot, vec![3]);
        s.cool(10 + HOT_NS);
        assert_eq!(s.hot, vec![3]);
        s.cool(11 + HOT_NS);
        assert!(s.hot.is_empty() && !s.is_hot[3]);
    }
}
