//! Process settings installed before loading vendor libraries. A worker's
//! private overrides belong on its Command, never in this process.
use std::ffi::{OsStr, OsString};
use std::os::unix::ffi::OsStrExt;
use std::sync::Mutex;

static FROZEN: Mutex<bool> = Mutex::new(false);

/// Once the server can start threads, later loads may only confirm settings.
pub fn freeze() {
    *FROZEN.lock().unwrap() = true;
}

/// Install a group of startup settings together. On failure restore the
/// original values, including absent, empty and non-Unicode values.
///
/// # Safety
/// Until frozen, call only during startup with no concurrent environment
/// readers (including C libraries) or writers. The lock serializes groups
/// and the transition to read-only, but cannot protect foreign readers.
// TODO(rusty-bends-overhaul): after freeze no install writes, and failed groups undo changes in reverse order.
pub unsafe fn install(settings: &[(&str, &OsStr)]) -> Result<(), String> {
    let frozen = FROZEN.lock().map_err(|_| "environment setup failed")?;
    let mut rollback = Rollback(Vec::new());
    for &(key, value) in settings {
        if key.is_empty() || key.as_bytes().contains(&0) || key.contains('=') {
            return Err("invalid environment variable name".into());
        }
        if value.as_bytes().contains(&0) {
            return Err(format!("invalid value for {key}"));
        }
        let old = Previous {
            key,
            engine: std::env::var_os(key),
            #[cfg(feature = "openrattle-native")]
            library: unsafe { native::get(key) },
        };
        let same = old.engine.as_deref() == Some(value);
        #[cfg(feature = "openrattle-native")]
        let same = same && old.library.as_deref() == Some(value);
        if same {
            continue;
        }
        if *frozen {
            return Err(format!("{key} would change after server startup"));
        }
        // SAFETY: exclusive startup, with both strings validated above.
        // Cargo's std already updates libc. Native std only updates its
        // private change list, also used when a worker inherits variables.
        rollback.0.reserve(1);
        #[cfg(feature = "openrattle-native")]
        unsafe {
            native::write(key, Some(value))?
        };
        rollback.0.push(old);
        unsafe { std::env::set_var(key, value) };
    }
    rollback.0.clear();
    Ok(())
}

struct Previous<'a> {
    key: &'a str,
    engine: Option<OsString>,
    #[cfg(feature = "openrattle-native")]
    library: Option<OsString>,
}

struct Rollback<'a>(Vec<Previous<'a>>);

impl Drop for Rollback<'_> {
    fn drop(&mut self) {
        while let Some(old) = self.0.pop() {
            // SAFETY: this private guard never outlives install or its lock.
            // Never let initialization proceed with a partial deployment.
            unsafe {
                #[cfg(feature = "openrattle-native")]
                if native::write(old.key, old.library.as_deref()).is_err() {
                    std::process::abort();
                }
                match old.engine {
                    Some(v) => std::env::set_var(old.key, v),
                    None => std::env::remove_var(old.key),
                }
            }
        }
    }
}

#[cfg(feature = "openrattle-native")]
mod native {
    use super::*;
    use std::ffi::{c_char, CStr, CString};
    use std::os::unix::ffi::OsStringExt;

    unsafe extern "C" {
        fn getenv(name: *const c_char) -> *const c_char;
        fn setenv(name: *const c_char, value: *const c_char, replace: i32) -> i32;
        fn unsetenv(name: *const c_char) -> i32;
    }

    pub(super) unsafe fn get(key: &str) -> Option<OsString> {
        let name = CString::new(key).unwrap();
        // SAFETY: copy the library value while the environment is stable.
        let p = unsafe { getenv(name.as_ptr()) };
        if p.is_null() {
            None
        } else {
            Some(OsString::from_vec(
                unsafe { CStr::from_ptr(p) }.to_bytes().to_vec(),
            ))
        }
    }

    pub(super) unsafe fn write(key: &str, value: Option<&OsStr>) -> Result<(), String> {
        let name = CString::new(key).unwrap();
        // SAFETY: validated, terminated strings live through each call.
        // The caller excludes concurrent access, including during rollback.
        let bytes = value.map(|v| CString::new(v.as_bytes()).unwrap());
        let rc = match &bytes {
            Some(v) => unsafe { setenv(name.as_ptr(), v.as_ptr(), 1) },
            None => unsafe { unsetenv(name.as_ptr()) },
        };
        if rc != 0 {
            let error = crate::c_error::last();
            return Err(format!("cannot update {key}: {error}"));
        }
        Ok(())
    }
}
