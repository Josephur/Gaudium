//! Multi-card infrastructure for NemoChonk on Direct-SCAL.
//!
//! # Audit of single-card-per-process assumptions in the existing Direct path
//!
//! Before designing multi-card workers, every single-card assumption across `gaudium` and
//! `g2cf-exec` was audited:
//!
//! 1. **`g2cf-exec` (`crates/g2cf-exec/src/runtime.rs:599`, `dag/session.rs`)**:
//!    `Device::initialize` calls `hlthunk_open(HLTHUNK_DEVICE_GAUDI2, ptr::null())`, always
//!    opening the first Gaudi 2 card. `DagSession::open*` takes no PCI bus ID.
//!    `runtime::lease()` reads one process-wide `GAUDI_CARD_OWNER` / `GAUDI_CARDLOCK_DIR`.
//! 2. **`gaudium/src/media/probe.rs:12`**:
//!    `ACCEL_CONTROL_PATH` hardcodes `/dev/accel/accel_controlD0`; `probe_hw_media()` and
//!    `dram_usage()` always query card 0 (`probe_hw_media_at` / `dram_usage_at` take `&Path`
//!    and are reused per PCI card via [`pci::CardDeviceInfo`]).
//! 3. **`gaudium/src/engine/direct_hbm.rs`**:
//!    `static CARD: OnceLock<u64>` caches one card's HBM size from `accel_controlD0`,
//!    `static CHECKS` tracks one process-wide pre-open check, and `room_for` checks free HBM
//!    on `accel_controlD0`.
//! 4. **`gaudium/src/engine/shared/lease.rs`** and **`gaudium/src/engine/qwen4/direct/device.rs`**:
//!    `static OPEN: AtomicBool` and `static GRANTED: AtomicBool` enforce at most one active
//!    `Lease` per process; `Context::open` passes `ptr::null()` to `hlthunk_open`.
//! 5. **`gaudium/src/card_meter.rs:107`**:
//!    `Card::open()` inspects `/proc/self/fd` for `/dev/accel/accel*` and errors unless the
//!    process holds exactly one card descriptor.
//! 6. **`gaudium/src/live_report.rs`**:
//!    Process-wide statics (`IN_MEMORY`, `QUEUE_MEMBER`, `PROGRESS_AT_MS`, `BUSY`, `FORWARD`),
//!    filename `{tag}.{pid}.json`, and `GAUDI_CARD_ACCEL_INDEX` (default `"0"`) assume one
//!    active device opener per PID.
//! 7. **`gaudium/src/engine/direct_owner.rs`, `direct_batch_worker.rs`**:
//!    `Owner::open` acquires one `Lease` + `LiveReporter`; `Proxy` spawns one worker child
//!    process holding the whole model.
//! 8. **`gaudium/src/server/card_queue.rs:81`, `server/direct/aliases.rs`, `engine/direct_plans.rs`**:
//!    `card_queue` defaults to `accel_controlD0` and one lock directory; `Route::fits` checks
//!    a single scalar `bytes <= limit_of(capacity)`; `direct_plans::made_of` keys cache entries
//!    on `direct_hbm::limit()`.
//!
//! **Design consequence:** One worker subprocess per card (chosen by canonical PCI address)
//! preserves Gaudium's fault isolation (`direct_left.rs` already tracks a `Vec` of worker PIDs),
//! isolates vendor `libscal`/`libhl-thunk` process-global state and `SCAL_CFG_OVERRIDE_PATH`,
//! gives each card its own `LiveReporter` PID record and `card_meter` counter, and reduces
//! single-card Nano to `N = 1` of the exact same coordinator + worker code.

#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
mod dag_sched;
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
pub mod decode_cache;
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
pub mod decode_stage_join;
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
pub mod direct_stage;
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
pub(crate) mod fp8_ffn_fused;
pub(crate) mod fp8_linear;
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
mod residual_write;
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
pub mod live_bench;
mod lossless;
pub mod pci;
pub mod placement;
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
pub mod prefill_cache;
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
pub mod stage_vision;
pub mod stage_loader;
pub mod transport;
pub mod worker;
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
pub mod wres_fused;
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
mod window_fit;
#[cfg(all(test, target_os = "linux", target_arch = "x86_64"))]
pub(in crate::engine::nemochonk) mod window_fit_for_tests {
    pub(in crate::engine::nemochonk) use super::window_fit::{
        try_single_or_flush_with_tables, undone, PrepareError, ReclaimTarget,
    };
}
