//! The anonymous mapping of the engine's large buffers.

use super::{Admitted, HUGE_PAGE};
use std::ffi::c_void;

const PROT_READ: i32 = 1;
const PROT_WRITE: i32 = 2;
const MAP_PRIVATE: i32 = 0x02;
const MAP_ANONYMOUS: i32 = 0x20;
const MADV_HUGEPAGE: i32 = 14;
const MADV_NOHUGEPAGE: i32 = 15;

unsafe extern "C" {
    fn mmap(addr: *mut c_void, len: usize, prot: i32, flags: i32, fd: i32, off: i64)
        -> *mut c_void;
    fn getpagesize() -> i32;
    fn munmap(addr: *mut c_void, len: usize) -> i32;
    fn madvise(addr: *mut c_void, len: usize, advice: i32) -> i32;
}

/// One anonymous private mapping, unmapped on drop.
#[derive(Debug)]
pub struct AnonMap {
    ptr: *mut u8,
    len: usize,
}

// SAFETY: the mapping is plain memory owned by this value; nothing in it is tied to a thread.
unsafe impl Send for AnonMap {}
unsafe impl Sync for AnonMap {}

impl AnonMap {
    /// Bytes a mapping for `bytes` takes: `bytes` rounded up to whole huge pages (the verified
    /// `align_up`), at least one.
    pub fn mapped_len(bytes: u64) -> u64 {
        crate::decisions::align_up(bytes.max(1), HUGE_PAGE)
    }

    /// Maps room for `bytes` (see [`Self::mapped_len`]), taken out of `leave`. The pages are
    /// not touched.
    pub fn new(bytes: u64, leave: &mut Admitted) -> Result<Self, String> {
        Self::map_aligned(bytes, HUGE_PAGE, MADV_HUGEPAGE, leave)
    }

    /// Maps room for `bytes` that are written once and read back later (a segment of the
    /// host-RAM store), of [`Self::mapped_len`] bytes in ordinary pages.
    ///
    /// Huge pages are not asked for: a host that has read a checkpoint from disk has no free
    /// ones left, and the kernel then moves memory around for each, inside the copy that writes
    /// it. Measured on a Gaudi 2 host in that state: 0.24 GiB/s into huge pages, 3.7 into
    /// ordinary ones with two threads and 9.3 with six, and both are read back at one rate.
    pub fn stored(bytes: u64, leave: &mut Admitted) -> Result<Self, String> {
        let page = Self::base_mapped_len(1).ok_or("invalid base page size")?;
        Self::map_aligned(Self::mapped_len(bytes), page, MADV_NOHUGEPAGE, leave)
    }

    /// Bytes charged for a sparse-access table, rounded to ordinary pages.
    pub fn base_mapped_len(bytes: u64) -> Option<u64> {
        // SAFETY: getpagesize has no arguments or side effects.
        let page = u64::try_from(unsafe { getpagesize() }).ok()?;
        bytes.max(1).checked_next_multiple_of(page)
    }

    pub fn base_pages(bytes: u64, leave: &mut Admitted) -> Result<Self, String> {
        let page = Self::base_mapped_len(1).ok_or("invalid base page size")?;
        Self::map_aligned(bytes, page, MADV_NOHUGEPAGE, leave)
    }

    fn map_aligned(
        bytes: u64,
        align: u64,
        advice: i32,
        leave: &mut Admitted,
    ) -> Result<Self, String> {
        let len = bytes
            .max(1)
            .checked_next_multiple_of(align)
            .and_then(|n| usize::try_from(n).ok())
            .filter(|&n| n <= isize::MAX as usize)
            .ok_or_else(|| format!("a mapping of {bytes} bytes does not fit this address space"))?;
        leave.draw(len as u64)?;
        // Only huge-page allocations require extra space to align the mapping.
        let span = len
            .checked_add(if advice == MADV_HUGEPAGE {
                align as usize
            } else {
                0
            })
            .ok_or_else(|| format!("a mapping of {bytes} bytes overflows"))?;
        // SAFETY: a fresh anonymous mapping at an address the kernel picks.
        let raw = unsafe {
            mmap(
                std::ptr::null_mut(),
                span,
                PROT_READ | PROT_WRITE,
                MAP_PRIVATE | MAP_ANONYMOUS,
                -1,
                0,
            )
        };
        if raw as isize == -1 || raw.is_null() {
            return Err(format!(
                "host memory: mapping {len} bytes failed: {}",
                std::io::Error::last_os_error()
            ));
        }
        let base = raw as usize;
        let start = base.next_multiple_of(align as usize);
        let (head, tail) = (start - base, base + span - (start + len));
        // SAFETY: both ranges lie inside the mapping made above and are not used after this.
        unsafe {
            if head > 0 {
                munmap(base as *mut c_void, head);
            }
            if tail > 0 {
                munmap((start + len) as *mut c_void, tail);
            }
            // advice only: a kernel without transparent huge pages keeps 4 KiB pages
            madvise(start as *mut c_void, len, advice);
        }
        Ok(Self {
            ptr: start as *mut u8,
            len,
        })
    }

    pub fn len(&self) -> usize {
        self.len
    }

    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    pub fn as_ptr(&self) -> *const u8 {
        self.ptr
    }

    pub fn as_mut_ptr(&mut self) -> *mut u8 {
        self.ptr
    }

    pub fn as_slice(&self) -> &[u8] {
        // SAFETY: the mapping is readable for `len` bytes while `self` lives.
        unsafe { std::slice::from_raw_parts(self.ptr, self.len) }
    }

    pub fn as_mut_slice(&mut self) -> &mut [u8] {
        // SAFETY: the mapping is uniquely owned and writable for `len` bytes.
        unsafe { std::slice::from_raw_parts_mut(self.ptr, self.len) }
    }
}

impl Drop for AnonMap {
    fn drop(&mut self) {
        // SAFETY: exactly the range kept by `new`.
        unsafe {
            munmap(self.ptr as *mut c_void, self.len);
        }
    }
}
