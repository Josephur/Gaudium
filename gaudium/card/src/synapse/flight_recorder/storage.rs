//! The two mappings of the flight recorder: its record file and the card's sync-object block.

use std::ffi::{c_char, c_int, c_void, CString};
use std::fs::OpenOptions;
use std::os::unix::io::AsRawFd;
use std::path::Path;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};

use crate::decisions as v;

use super::format::{Header, Record};
use super::*;

// ---- the record file ----

/// The record file, mapped read-write and shared.
pub(super) struct RecordFile {
    base: *mut u8,
    bytes: usize,
    pub(super) capacity: u64,
    pub(super) count: u64,
}

// SAFETY: the mapping is owned by one recorder; the opening thread hands it to the polling
// thread and takes it back after the join, never both at once.
unsafe impl Send for RecordFile {}

impl RecordFile {
    pub(super) fn create(path: &Path, mib: u64, sleep_us: u32) -> Result<Self, String> {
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

    pub(super) fn header(&self) -> *mut Header {
        self.base as *mut Header
    }

    pub(super) fn set_state(&self, s: u32) {
        // SAFETY: header field inside the mapping; volatile so a reader of the file sees it.
        unsafe { std::ptr::addr_of_mut!((*self.header()).state).write_volatile(s) }
    }

    pub(super) fn set_u64(&self, field: impl FnOnce(*mut Header) -> *mut u64, x: u64) {
        // SAFETY: `field` projects to a field of the header inside the mapping.
        unsafe { field(self.header()).write_volatile(x) }
    }

    /// Opens device session `session`: not stopped any more, and a session mark.
    pub(super) fn begin_session(&self, session: u32) {
        // SAFETY: header fields inside the mapping.
        unsafe {
            std::ptr::addr_of_mut!((*self.header()).session).write_volatile(session);
            std::ptr::addr_of_mut!((*self.header()).t_end_ns).write_volatile(0);
        }
        self.note("");
        self.set_state(STATE_STARTING);
    }

    pub(super) fn get_u64(&self, field: impl FnOnce(*mut Header) -> *mut u64) -> u64 {
        // SAFETY: `field` projects to a field of the header inside the mapping.
        unsafe { field(self.header()).read_volatile() }
    }

    pub(super) fn sync(&self) {
        // SAFETY: the mapping made in `create`.
        unsafe { msync(self.base as *mut c_void, self.bytes, MS_ASYNC) };
    }

    pub(super) fn note(&self, text: &str) {
        let mut buf = [0u8; 256];
        let b = text.as_bytes();
        let n = b.len().min(buf.len() - 1);
        buf[..n].copy_from_slice(&b[..n]);
        // SAFETY: header field inside the mapping.
        unsafe { std::ptr::addr_of_mut!((*self.header()).note).write_volatile(buf) }
    }

    /// Appends one record to the ring.
    #[inline]
    pub(super) fn put(&mut self, t_ns: u64, sm: u16, obj: u16, val: u32) {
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
pub(super) struct DeviceBlock {
    base: *const u8,
    bytes: usize,
}

// SAFETY: a read-only mapping owned by one recorder (see `RecordFile`).
unsafe impl Send for DeviceBlock {}

impl DeviceBlock {
    /// Maps the block a second time, read-only, through the driver library the runtime loaded.
    pub(super) fn map(fd: c_int) -> Result<(Self, u64), String> {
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
    pub(super) fn read(&self, off: usize) -> u32 {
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

// ---- C library ----

type GetHwBlock = unsafe extern "C" fn(c_int, u64, *mut u32, *mut u64) -> c_int;

const RTLD_NOW: c_int = 2;
const RTLD_NOLOAD: c_int = 4;
const PROT_READ: c_int = 1;
const PROT_WRITE: c_int = 2;
const MAP_SHARED: c_int = 1;
const MAP_FAILED: *mut c_void = !0usize as *mut c_void;
const MS_ASYNC: c_int = 1;
pub(super) const SIG_BLOCK: c_int = 0;
pub(super) const PR_SET_TIMERSLACK: c_int = 29;

unsafe extern "C" {
    fn dlopen(filename: *const c_char, flags: c_int) -> *mut c_void;
    fn dlsym(handle: *mut c_void, symbol: *const c_char) -> *mut c_void;
    fn dlclose(handle: *mut c_void) -> c_int;
    fn mmap(addr: *mut c_void, len: usize, prot: c_int, flags: c_int, fd: c_int, off: i64) -> *mut c_void;
    fn munmap(addr: *mut c_void, len: usize) -> c_int;
    fn msync(addr: *mut c_void, len: usize, flags: c_int) -> c_int;
    fn posix_fallocate(fd: c_int, offset: i64, len: i64) -> c_int;
    pub(super) fn sigfillset(set: *mut c_void) -> c_int;
    pub(super) fn pthread_sigmask(how: c_int, set: *const c_void, old: *mut c_void) -> c_int;
    pub(super) fn prctl(option: c_int, ...) -> c_int;
}
