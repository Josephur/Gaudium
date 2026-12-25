//! Gaudium — Intel Gaudi 2 Inference Engine (RustyBends v1: Verified Core, Rust Shell).
//!
//! All pure domain state machines, accounting, budgets, and bounds are formally verified
//! in `verified/*.bend` at build time (Bend 2 `--check-only` + Lean `--verdict`) and
//! emitted as zero-overhead pure Rust into `OUT_DIR/verified.rs`.

/// The process allocator: the system allocator, with a per-thread heap count that only a
/// metered task (the PDF reader) turns on ([`heap_meter`]).
#[global_allocator]
static ALLOCATOR: heap_meter::Meter = heap_meter::Meter;

pub mod verified {
    #![allow(dead_code, clippy::all)]
    include!(concat!(env!("OUT_DIR"), "/verified.rs"));
}

pub mod audio;
pub mod base64;
pub mod cache_ram;
mod card_meter;
pub(crate) mod checkpoint_id;
pub mod circuit_breaker;
pub mod core;
pub mod dfusion;
pub mod engine;
pub mod fp8;
pub mod ghost;
pub mod gguf;
pub mod grammar;
pub mod heap_meter;
pub mod host_clock;
pub mod hostmem;
pub mod json;
pub mod kernels;
pub mod live_profile;
pub mod live_report;
mod logit_row;
pub mod logprobs;
pub mod media;
pub mod mme;
pub mod model_spec;
pub mod model_text;
pub mod moe_cache;
pub mod nic;
pub mod observatory;
pub mod pdf;
pub mod prefix_park;
pub mod prompt_store;
pub mod proto;
pub mod safetensors;
pub mod sampler;
pub mod sampler_penalty;
pub mod server;
pub mod signals;
pub mod steer;
pub mod weight_patch;
pub mod synapse;
pub mod tls;
pub mod tls_cert;
pub mod tokenizer;
pub mod weight_compare;
pub mod tree;
pub mod vision;
mod wide;

/// The crate version, then the commit the build was given in `GAUDIUM_BUILD_COMMIT`, if any: what
/// `gaudium --version` prints and the web page shows.
pub fn version() -> String {
    version_of(option_env!("GAUDIUM_BUILD_COMMIT"))
}

fn version_of(commit: Option<&str>) -> String {
    let version = env!("CARGO_PKG_VERSION");
    match commit.map(str::trim).filter(|c| !c.is_empty()) {
        Some(commit) => format!("{version} ({commit})"),
        None => version.into(),
    }
}

#[test]
fn the_version_names_the_commit_of_a_build_that_was_given_one() {
    let plain = env!("CARGO_PKG_VERSION");
    assert_eq!(version_of(Some(" 0123abcd\n")), format!("{plain} (0123abcd)"));
    for none in [None, Some(""), Some(" ")] {
        assert_eq!(version_of(none), plain);
    }
}
