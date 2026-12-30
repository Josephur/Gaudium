//! Host inference engine for Intel Gaudi 2.
//!
//! The default host build uses the checked-in snapshot for domain state and
//! accounting. Separate verification targets describe their own coverage.

/// Meter allocations for bounded tasks such as PDF decoding. OpenRattle
/// requires the allocator to be installed in the executable's crate.
#[cfg(not(feature = "openrattle-native"))]
#[global_allocator]
static ALLOCATOR: heap_meter::Meter = heap_meter::Meter;

pub use gaudium_base::{
    base64, child_program, circuit_breaker, fp8, fp8_names, graph, heap_meter, host_clock, hostmem, json, log_behind,
    own_files, prefix_park, safetensors, signals, tls, tls_cert, verified,
};
pub use gaudium_pictures::{audio, image, pdf};
#[cfg(all(any(feature = "rattle", feature = "openrattle-native"), target_os = "linux", target_arch = "x86_64"))]
pub use gaudium_base::panic_guard;
#[allow(unused_imports)]
pub(crate) use gaudium_base::{card_meter, logit_row, wide};
pub(crate) use gaudium_base::threads;
pub use gaudium_card::{live_profile, live_report, mme, synapse};

pub mod media {
    pub use gaudium_video::*;
    pub use crate::engine::mem_report::record_vdec_in_mem_report;
}

/// When a unit test of `gaudium` runs CPU video decoding, `gaudium_video::soft::process`
/// re-execs `/proc/self/exe --video-decoder`; in a test binary `main` is libtest, so intercept
/// that flag before `main` and serve the sandboxed decoder loop directly.
#[cfg(all(test, target_os = "linux"))]
mod video_decoder_test_entry {
    #[allow(unsafe_code)]
    extern "C" fn maybe_serve() {
        // (the children of this test program are its own tests)
        crate::child_program::serves_children();
        let Ok(cmdline) = std::fs::read("/proc/self/cmdline") else {
            return;
        };
        if cmdline.split(|&b| b == 0).any(|a| a == crate::media::soft::process::ARGUMENT.as_bytes()) {
            crate::media::soft::process::serve();
        }
        #[cfg(all(feature = "rattle-trial", target_arch = "x86_64"))]
        if let Some(arg) = cmdline.split(|&b| b == 0).nth(1).and_then(|a| std::str::from_utf8(a).ok()) {
            crate::server::panic_peer(arg);
        }
    }

    #[used]
    #[link_section = ".init_array"]
    static INIT: extern "C" fn() = maybe_serve;
}

pub mod cache_ram;
pub(crate) mod checkpoint_id;
pub mod core;
pub mod dfusion;
pub mod engine;
pub mod ghost;
pub mod gguf;
pub mod grammar;
pub mod shared_mem;
pub mod logprobs;
pub mod model_spec;
pub mod model_text;
pub mod moe_cache;
pub mod nic;
pub mod observatory;
pub mod own_card;
pub mod prompt_capture;
pub mod prompt_store;
pub mod proto;
pub mod sampler;
pub mod sampler_penalty;
pub mod server;
pub mod steer;
pub mod stock_config;
pub mod weight_patch;
pub mod tokenizer;
pub mod weight_compare;
pub mod tree;
pub mod vision;

static BUILD_COMMIT: std::sync::OnceLock<Option<&'static str>> = std::sync::OnceLock::new();

/// Records the commit id baked into the binary (`GAUDIUM_BUILD_COMMIT`). Called once at the
/// start of `main()` so a new commit or dirty tree does not rebuild the library crate.
pub fn set_build_commit(commit: Option<&'static str>) {
    let _ = BUILD_COMMIT.set(commit);
}

/// The crate version, then the commit the build was given in `GAUDIUM_BUILD_COMMIT`, if any: what
/// `gaudium --version` prints and the web page shows. A native OpenRattle build says so.
pub fn version() -> String {
    version_of(BUILD_COMMIT.get().copied().flatten(), cfg!(feature = "openrattle-native"))
}

fn version_of(commit: Option<&str>, native: bool) -> String {
    let version = env!("CARGO_PKG_VERSION");
    let commit = commit.map(str::trim).filter(|c| !c.is_empty());
    match (commit, native) {
        (Some(commit), false) => format!("{version} ({commit})"),
        (Some(commit), true) => format!("{version} ({commit}, OpenRattle, unproved link)"),
        (None, false) => version.into(),
        (None, true) => format!("{version} (OpenRattle, unproved link)"),
    }
}

#[test]
fn the_version_names_the_commit_of_a_build_that_was_given_one() {
    let plain = env!("CARGO_PKG_VERSION");
    assert_eq!(version_of(Some(" 0123abcd\n"), false), format!("{plain} (0123abcd)"));
    assert_eq!(version_of(Some("0123abcd"), true), format!("{plain} (0123abcd, OpenRattle, unproved link)"));
    for none in [None, Some(""), Some(" ")] {
        assert_eq!(version_of(none, false), plain);
        assert_eq!(version_of(none, true), format!("{plain} (OpenRattle, unproved link)"));
    }
}

/// Propagate a planner panic where unwinding is supported. The native
/// aborting runtime has no panic payload to resume after a thread join.
pub(crate) fn joined<T>(result: std::thread::Result<T>) -> T {
    match result {
        Ok(value) => value,
        #[cfg(not(feature = "openrattle-native"))]
        Err(payload) => std::panic::resume_unwind(payload),
        #[cfg(feature = "openrattle-native")]
        Err(never) => match never {},
    }
}
