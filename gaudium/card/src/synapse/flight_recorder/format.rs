//! The flight recorder's file format and front options, and the sync objects it follows.

use std::ffi::c_int;
use std::path::{Path, PathBuf};
use std::sync::atomic::AtomicU32;
use std::sync::{Mutex, OnceLock};
use std::time::Instant;

use crate::decisions as v;

use super::storage::RecordFile;
use super::*;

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
    pub(super) path: Option<PathBuf>,
    pub(super) sleep_us: Option<u32>,
    pub(super) mib: Option<u64>,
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

pub(super) static CONFIG: OnceLock<Config> = OnceLock::new();
pub(super) static SESSIONS: AtomicU32 = AtomicU32::new(0);
/// The record file and its clock between two device sessions (a later session continues it).
pub(super) static PARKED: Mutex<Option<(RecordFile, Instant)>> = Mutex::new(None);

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
pub fn find_device_fd() -> Option<c_int> {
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
