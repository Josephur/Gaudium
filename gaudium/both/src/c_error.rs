//! The error of a call into the C library.

use std::ffi::c_int;
use std::io::Error;

unsafe extern "C" {
    fn __errno_location() -> *mut c_int;
}

/// What the C library says went wrong in this thread's last call that failed. It keeps that number
/// itself, and a standard library that makes its system calls on its own does not know it.
pub fn last() -> Error {
    // SAFETY: the C library's place for this thread's number, which is always there.
    Error::from_raw_os_error(unsafe { *__errno_location() })
}
