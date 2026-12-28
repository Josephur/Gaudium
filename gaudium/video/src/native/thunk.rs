//! The five driver library calls the decoder cores need, resolved at run time.

use std::ffi::{c_char, c_int, c_void, CString};
use std::os::fd::{AsRawFd, OwnedFd};
use std::sync::atomic::{AtomicBool, Ordering};

const RTLD_NOW: c_int = 2;
const DEVICE_GAUDI2: c_int = 4;

unsafe extern "C" {
    fn dlopen(filename: *const c_char, flag: c_int) -> *mut c_void;
    fn dlsym(handle: *mut c_void, symbol: *const c_char) -> *mut c_void;
}

type Open = unsafe extern "C" fn(c_int, *const c_char) -> c_int;
type Close = unsafe extern "C" fn(c_int) -> c_int;
type MapHost = unsafe extern "C" fn(c_int, *mut c_void, u64, u64) -> u64;
type Unmap = unsafe extern "C" fn(c_int, u64) -> c_int;
type WaitInterrupt = unsafe extern "C" fn(c_int, *mut c_void, u64, u32, u64, *mut u32) -> c_int;

/// The driver library and one open device.
pub(super) struct Thunk {
    pub fd: c_int,
    /// Opened here through the driver library.
    opened: bool,
    /// Another process's open card. Closed after the last use of `fd`.
    _borrowed: Option<OwnedFd>,
    close: Close,
    map: MapHost,
    unmap: Unmap,
    wait: WaitInterrupt,
    /// Set when a core could not be stopped. Its memory then stays mapped until the device closes.
    lost: AtomicBool,
}

fn library() -> Result<*mut c_void, String> {
    for name in ["libhl-thunk.so", "/usr/lib/habanalabs/libhl-thunk.so"] {
        let c = CString::new(name).unwrap();
        // SAFETY: a valid library name. The handle is kept for the life of the process, as the
        // engine's own copy is.
        let h = unsafe { dlopen(c.as_ptr(), RTLD_NOW) };
        gaudium_base::signals::reassert();
        if !h.is_null() {
            return Ok(h);
        }
    }
    Err("the driver library libhl-thunk.so is not installed".into())
}

fn symbol<T: Copy>(lib: *mut c_void, name: &str) -> Result<T, String> {
    assert_eq!(size_of::<T>(), size_of::<*mut c_void>());
    let c = CString::new(name).unwrap();
    // SAFETY: a live library handle and a valid name.
    let p = unsafe { dlsym(lib, c.as_ptr()) };
    if p.is_null() {
        return Err(format!("{name} not found in the driver library"));
    }
    // SAFETY: each caller names the type that the driver library's header gives this function.
    Ok(unsafe { std::mem::transmute_copy(&p) })
}

impl Thunk {
    /// Opens the card for decoding alone. The caller must hold the card: only one process may.
    pub fn open() -> Result<Self, String> {
        let open: Open = symbol(library()?, "hlthunk_open")?;
        gaudium_both::before_a_card()?;
        // SAFETY: the documented signature; no bus id means the first free card of this kind.
        let fd = unsafe { open(DEVICE_GAUDI2, std::ptr::null()) };
        gaudium_base::signals::reassert();
        if fd < 0 {
            return Err(format!("cannot open the card (status {fd})"));
        }
        Self::attach(fd, true, None)
    }

    /// Uses a card that this process has open already. `fd` must stay open longer than this value.
    pub fn shared(fd: c_int) -> Result<Self, String> {
        Self::attach(fd, false, None)
    }

    pub fn borrowed(fd: OwnedFd) -> Result<Self, String> {
        Self::attach(fd.as_raw_fd(), false, Some(fd))
    }

    /// Whether the driver library is installed.
    pub fn installed() -> bool {
        library().is_ok()
    }

    fn attach(fd: c_int, opened: bool, borrowed: Option<OwnedFd>) -> Result<Self, String> {
        let lib = library()?;
        Ok(Self {
            fd,
            opened,
            _borrowed: borrowed,
            close: symbol(lib, "hlthunk_close")?,
            map: symbol(lib, "hlthunk_host_memory_map")?,
            unmap: symbol(lib, "hlthunk_memory_unmap")?,
            wait: symbol(lib, "hlthunk_wait_for_interrupt")?,
            lost: AtomicBool::new(false),
        })
    }

    /// # Safety
    /// `p` must point to `bytes` mapped bytes that stay mapped until [`Thunk::unmap_host`].
    pub unsafe fn map_host(&self, p: *mut c_void, bytes: u64) -> Result<u64, String> {
        // SAFETY: the caller's promise.
        let va = unsafe { (self.map)(self.fd, p, 0, bytes) };
        if va == 0 || va == u64::MAX {
            return Err(format!("the driver did not map {bytes} bytes for the decoder"));
        }
        Ok(va)
    }

    pub fn unmap_host(&self, va: u64) {
        // A core that did not stop may still use this memory. The driver keeps the pages until the
        // device closes, and it stops the cores first.
        if self.lost.load(Ordering::Acquire) {
            return;
        }
        // SAFETY: `va` came from `map_host`, and every core that used it has stopped.
        let st = unsafe { (self.unmap)(self.fd, va) };
        if st != 0 {
            eprintln!("[vdec] unmap {va:#x}: status {st}");
        }
    }

    pub fn set_lost(&self) {
        self.lost.store(true, Ordering::Release);
    }

    pub fn is_lost(&self) -> bool {
        self.lost.load(Ordering::Acquire)
    }

    /// Sleeps until the 64-bit value at `word` reaches `target`, woken by the core's interrupt.
    /// `false` when the time is over first.
    pub fn wait(&self, word: *const u64, target: u64, core: u32, timeout_us: u64) -> Result<bool, String> {
        let mut status = 0u32;
        // SAFETY: `word` is live, 8-byte aligned memory of this process; the driver only reads it.
        let st = unsafe { (self.wait)(self.fd, word as *mut c_void, target, core, timeout_us, &mut status) };
        // SAFETY: as above. The core writes the value, so it is read as volatile.
        if unsafe { word.read_volatile() } >= target {
            return Ok(true);
        }
        // Statuses 1 and 2 are "busy" and "timed out".
        if st == 0 || matches!(status, 1 | 2) {
            return Ok(false);
        }
        Err(format!("waiting for decoder core {core}: status {st}/{status}"))
    }
}

impl Drop for Thunk {
    fn drop(&mut self) {
        if self.opened {
            // SAFETY: opened by `open`, and every user of the device holds this value.
            unsafe { (self.close)(self.fd) };
        }
    }
}
