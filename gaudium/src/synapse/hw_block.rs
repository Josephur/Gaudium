//! Shared `hlthunk_get_hw_block` + `mmap` helper for Gaudi 2 engine ARC DCCM mappings.
//!
//! Used by both `--nic-firmware` (`nic::cores`) and `--mme-firmware` (`mme::cores`) so the
//! driver FFI and page-mapping lifecycle live in one place.

use std::ffi::{c_char, c_int, c_void, CString};

type GetHwBlock = unsafe extern "C" fn(c_int, u64, *mut u32, *mut u64) -> c_int;

const RTLD_NOW: c_int = 2;
const RTLD_NOLOAD: c_int = 4;
const PROT_READ: c_int = 1;
const PROT_WRITE: c_int = 2;
const MAP_SHARED: c_int = 1;
const MAP_FAILED: *mut c_void = !0usize as *mut c_void;

unsafe extern "C" {
    fn dlopen(filename: *const c_char, flags: c_int) -> *mut c_void;
    fn dlsym(handle: *mut c_void, symbol: *const c_char) -> *mut c_void;
    fn dlclose(handle: *mut c_void) -> c_int;
    fn mmap(addr: *mut c_void, len: usize, prot: c_int, flags: c_int, fd: c_int, off: i64) -> *mut c_void;
    fn munmap(addr: *mut c_void, len: usize) -> c_int;
}

/// Maps the Gaudi 2 hardware register/DCCM block at physical `addr` from an already-open
/// accel device descriptor `fd`, checking that the returned block is at least `min_bytes`.
pub(crate) fn map_hw_block(fd: c_int, addr: u64, min_bytes: u64) -> Result<(*mut u32, u64), String> {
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
    let st = unsafe { get_block(fd, addr, &mut size, &mut handle) };
    // SAFETY: matches the dlopen above.
    unsafe { dlclose(h) };
    if st != 0 {
        return Err(format!("no mapping handle for block {addr:#x} (status {st})"));
    }
    if u64::from(size) < min_bytes {
        return Err(format!(
            "block {addr:#x} has {size} bytes, expected at least {min_bytes}"
        ));
    }
    // SAFETY: a shared mapping of the block the driver handed out, as the runtime maps it.
    let p = unsafe {
        mmap(
            std::ptr::null_mut(),
            size as usize,
            PROT_READ | PROT_WRITE,
            MAP_SHARED,
            fd,
            handle as i64,
        )
    };
    if p == MAP_FAILED {
        return Err(format!(
            "map block {addr:#x}: {}",
            std::io::Error::last_os_error()
        ));
    }
    Ok((p as *mut u32, u64::from(size)))
}

/// Unmaps a block previously returned by [`map_hw_block`].
///
/// # Safety
/// `base` and `bytes` must match a live mapping returned by [`map_hw_block`].
pub(crate) unsafe fn unmap_hw_block(base: *mut u32, bytes: u64) {
    // SAFETY: caller guarantees `base`/`bytes` came from `map_hw_block`.
    unsafe {
        munmap(base as *mut c_void, bytes as usize);
    }
}
