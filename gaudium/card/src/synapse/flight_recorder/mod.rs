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
//! capacity and slots, record offsets in the file) are verified in `gaudium/decisions/src/flight_recorder.rs`.
//! Which objects are worth reading, how often, and how a change becomes a record are telemetry
//! that decides nothing else, and stay here with tests.

mod format;
mod recorder;
mod storage;
#[cfg(test)]
mod tests;

pub use format::{
    child_options, configure, find_device_fd, is_accel_device, plan_offsets, pool_objects, Config,
    FrontOptions, Header, Record,
};
pub use gaudium_base::host_clock::thread_cpu_ns;
pub use recorder::{start_for_device, FlightRecorder};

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
pub(super) const HOT_NS: u64 = 100_000_000;
/// Objects of the rest read per pass, round robin.
pub(super) const COLD_QUOTA: u32 = 24;
/// Header refresh (heartbeat, totals) and stop check interval.
pub(super) const HOUSEKEEP_NS: u64 = 1_000_000;
/// Interval of the mark records.
pub const MARK_NS: u64 = 10_000_000;
