//! Process settings installed before loading vendor libraries. A worker's
//! private overrides belong on its Command, never in this process.
use std::collections::BTreeMap;
use std::ffi::{OsStr, OsString};
use std::os::unix::ffi::OsStrExt;
use std::sync::Mutex;

pub struct BeforeGraph {
    images: ScalImages,
    before: BTreeMap<String, Option<OsString>>,
}

static FROZEN: Mutex<Option<BeforeGraph>> = Mutex::new(None);

/// An unset SCAL image path selects stock firmware. Graph setup may fill
/// that gap for Synapse, but a stock Direct opener must still see it unset.
/// Record the source of the setting, since an explicit path can have the
/// very same spelling as the default.
#[derive(Clone, Copy)]
pub struct ScalImages(Option<&'static str>);

impl ScalImages {
    const KEY: &'static str = "HABANA_SCAL_BIN_PATH";

    // TODO(rusty-bends-overhaul): never infer a graph image directory in the process of a stock Direct opener.
    pub fn for_graph(default: &'static str, stock_in_process: bool) -> Self {
        // Lazy graph loads reuse the decision made before service threads.
        if let Some(server) = FROZEN.lock().unwrap().as_ref() {
            return server.images;
        }
        if stock_in_process {
            Self(None)
        } else {
            Self::for_probe(default)
        }
    }

    /// A separate graph process has no stock opener, even if its parent
    /// froze startup with only Direct aliases.
    pub fn for_probe(default: &'static str) -> Self {
        let infer = std::env::var_os(Self::KEY).is_none() && std::path::Path::new(default).is_dir();
        Self(infer.then_some(default))
    }

    pub fn graph_default(self) -> Option<(&'static str, &'static OsStr)> {
        self.0.map(|path| (Self::KEY, OsStr::new(path)))
    }

    /// Capture only the keys graph startup will change, including absent
    /// and empty values. Other launch settings stay live and unmodified.
    pub fn before_graph(self, settings: &[(&str, &OsStr)]) -> BeforeGraph {
        let mut before = BTreeMap::new();
        for &(key, value) in settings {
            let old = std::env::var_os(key);
            if old.as_deref() != Some(value) {
                before.insert(key.to_owned(), old);
            }
        }
        BeforeGraph {
            images: self,
            before,
        }
    }
}

impl BeforeGraph {
    /// Publish the selection only after the graph settings were installed.
    pub fn freeze_for_server(self) -> Result<(), String> {
        let mut frozen = FROZEN.lock().map_err(|_| "environment setup failed")?;
        if frozen.is_some() {
            return Err("server image selection already frozen".into());
        }
        *frozen = Some(self);
        Ok(())
    }
}

/// Close startup even when no graph was admitted. Later registry and
/// context checks can inspect new aliases but may never install settings.
// TODO(rusty-bends-overhaul): closing startup preserves the pre-graph snapshot, or freezes unchanged child settings.
pub fn finish_server_startup() -> Result<(), String> {
    let mut frozen = FROZEN.lock().map_err(|_| "environment setup failed")?;
    if frozen.is_none() {
        *frozen = Some(ScalImages(None).before_graph(&[]));
    }
    Ok(())
}

/// Start a worker or queue command with the environment from before graph
/// setup. Apply any grant, profile or other private overrides afterwards.
// TODO(rusty-bends-overhaul): graph defaults never replace inherited child settings or explicit profile selections.
pub fn child(mut cmd: crate::process::Command) -> crate::process::Command {
    if let Some(server) = FROZEN.lock().unwrap().as_ref() {
        for (key, old) in &server.before {
            match old {
                Some(value) => cmd.env(key, value),
                None => cmd.env_remove(key),
            };
        }
    }
    cmd
}

/// Allowlisted workers clear the command environment before copying keys.
/// Read those keys from the same snapshot used by inheriting commands.
pub fn child_value(key: &str, current: Option<OsString>) -> Option<OsString> {
    let frozen = FROZEN.lock().unwrap();
    match frozen.as_ref().and_then(|s| s.before.get(key)) {
        Some(original) => original.clone(),
        None => current,
    }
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
        if frozen.is_some() {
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
