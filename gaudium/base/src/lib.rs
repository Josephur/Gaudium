//! Gaudium base crate: the engine's states and plans, host memory, clocks and counters, TLS.
#![allow(dead_code)]

#[cfg(test)]
#[global_allocator]
static ALLOCATOR: heap_meter::Meter = heap_meter::Meter;

pub mod card_meter;
pub mod card_node;
pub mod child_program;
pub mod core;
pub mod ctx_budget;
pub mod digest;
pub mod fp8;
pub mod fp8_names;
pub mod graph;
pub mod heap_meter;
pub mod host_clock;
pub mod hostmem;
pub mod hw_block;
pub mod kernel_hash;
pub mod log_behind;
pub mod logit_row;
pub mod own_files;
pub mod prefix_park;
pub mod rattle_bounds;
pub mod sha256;
pub mod signals;
pub mod tls;
pub mod tls_cert;
pub mod wide;

// what lies in the crates below, under the names it always had here
pub use gaudium_both::{before_a_card, environment, process, threads};
#[cfg(target_os = "linux")]
pub use gaudium_both::{c_error, presence};
#[cfg(feature = "rattle")]
pub use gaudium_both::both;
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
pub use gaudium_both::panic_guard;
#[cfg(any(
    feature = "rattle-trial",
    all(feature = "test-support", not(any(feature = "rattle-trial", feature = "openrattle-native")), target_os = "linux", target_arch = "x86_64")
))]
pub use gaudium_both::{trial_panic, TRIAL_PANICS};
pub use gaudium_files::{base64, json, safetensors};
pub use gaudium_decisions as decisions;
/// The old name of [`decisions`], for branches that still use it.
pub use gaudium_decisions as verified;
