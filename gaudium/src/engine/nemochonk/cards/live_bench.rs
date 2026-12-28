//! Re-export of the shared model-agnostic multi-card live transport bench (`engine::multi_card::live_bench`)
//! preserving NemoChonk's CLI flags.

#![cfg(all(target_os = "linux", target_arch = "x86_64"))]

pub use crate::engine::multi_card::live_bench::{
    run_transport_bench_with_flags, serve_transport_worker, spawn_scoped_card_process,
    DirectCardMemoryIo, BENCH_SIZES,
};

/// CLI flag for running the live multi-card host-memory transport benchmark.
pub const TRANSPORT_BENCH_FLAG: &str = "--nemochonk-transport-bench";
/// Internal worker flag spawned once per PCI card by [`run_transport_bench`].
pub const TRANSPORT_WORKER_FLAG: &str = "--nemochonk-transport-worker";

/// Coordinator entry point (`--nemochonk-transport-bench [--cards PCI,...] [--iters N]`).
pub fn run_transport_bench(args: &[String]) -> Result<(), String> {
    run_transport_bench_with_flags(args, TRANSPORT_BENCH_FLAG, TRANSPORT_WORKER_FLAG)
}
