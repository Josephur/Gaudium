//! Verified RAII Intel Gaudi 2 device, stream, HBM allocator (`AllocGuard`), arena, and DMA shell.
//!
//! Every lifecycle transition delegates to `core::lifecycle::DeviceGuard` (proven in Bend 2),
//! every HBM allocation is accounted in `core::hbm::HbmLedgerGuard`, and `Drop` ALWAYS drains
//! all streams before releasing the device (`AGENTS.md` §8).

#[cfg(any(test, feature = "test-support"))]
use std::ffi::c_void;
use std::sync::atomic::AtomicBool;
use std::sync::Arc;
use std::thread;
use std::time::Duration;

use crate::core::hbm::HbmLedgerGuard;
use crate::core::lifecycle::DeviceGuard;
use crate::core::shapes::align_up_safe;
use crate::synapse::ffi::{
    syn_check, SynDeviceId, SynDeviceType, SynStreamHandle, SynapseApi, SynapseError, SYN_SUCCESS,
};
use crate::verified::{DevEvent, HbmCat};

mod launch;
mod memory;
mod open;
#[cfg(any(test, feature = "test-support"))]
pub mod tests;

pub use launch::DeviceEvent;
pub use memory::PinnedBuf;
pub use open::{record_teardown_outcome, should_free_device_memory, CompileSession};

use open::finish_partial_open_cleanup;

#[derive(Debug, Clone)]
pub struct HbmAllocRecord {
    pub addr: u64,
    pub bytes: u64,
    pub category: HbmCat,
    pub label: String,
}

/// Contiguous pre-allocated HBM arena for low-binding-count weight/state layouts (V2-ready).
#[derive(Debug, Clone)]
pub struct HbmArena {
    base: u64,
    capacity: u64,
    cursor: u64,
}

impl HbmArena {
    pub fn new(base: u64, capacity: u64) -> Self {
        Self {
            base,
            capacity,
            cursor: 0,
        }
    }

    pub fn base(&self) -> u64 {
        self.base
    }

    pub fn used(&self) -> u64 {
        self.cursor
    }

    pub fn capacity(&self) -> u64 {
        self.capacity
    }

    /// Sub-allocates `bytes` aligned up to `align` (div-by-zero safe via verified `align_up_safe`).
    /// Returns `(device_addr, offset_in_arena)`.
    pub fn suballoc(&mut self, bytes: u64, align: u64) -> Result<(u64, u64), SynapseError> {
        let aligned_off = align_up_safe(self.cursor, align);
        let end = aligned_off
            .checked_add(bytes)
            .ok_or_else(|| SynapseError::Guard("HbmArena offset overflow".into()))?;
        if end > self.capacity {
            return Err(SynapseError::Guard(format!(
                "HbmArena exhausted: need {end} > capacity {}",
                self.capacity
            )));
        }
        self.cursor = end;
        Ok((self.base + aligned_off, aligned_off))
    }
}

/// What one [`HpuDevice::hbm_copy`] did.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct HbmCopyStats {
    /// On the network DMA engines (else ordinary device-to-device copies).
    pub edma: bool,
    pub bytes: u64,
    pub ranges: u64,
    pub commands: u64,
    /// Draining the device's streams before the copy.
    pub drain_s: f64,
    /// Encoding and handing over the commands.
    pub submit_s: f64,
    /// Waiting for the copy to end.
    pub wait_s: f64,
    pub wall_s: f64,
}

/// Checked Gaudi 2 device handle enforcing Bend 2 lifecycle & `AllocGuard` invariants.
pub struct HpuDevice {
    pub live: Arc<crate::live_report::LiveReporter>,
    api: Arc<SynapseApi>,
    guard: DeviceGuard,
    dev_id: SynDeviceId,
    compute: SynStreamHandle,
    compute2: SynStreamHandle,
    h2d: SynStreamHandle,
    d2h: SynStreamHandle,
    /// Streams made after the open for a component's own copies ([`Self::create_stream`]):
    /// drained and destroyed with the four above.
    extra: Vec<SynStreamHandle>,
    ledger: HbmLedgerGuard,
    allocs: Vec<HbmAllocRecord>,
    shared_ws_addr: u64,
    shared_ws_size: u64,
    /// True from the open until the streams have been drained for the last time in `Drop`.
    /// What holds host memory mapped for this device reads it before it unmaps
    /// (`synapse/xfer.rs`).
    open: Arc<AtomicBool>,
    /// `--prefix-park-copy edma`: the transport on the idle network DMA engines, when it could be
    /// opened. While it holds a command that may still be running, no device memory is freed.
    net_edma: Option<super::net_edma::NetEdma>,
    /// `--flight-recorder`: the read-only poller of the compute sync manager, stopped and
    /// joined in `Drop` after the drain and before any device memory is freed.
    flight: Option<super::flight_recorder::FlightRecorder>,
    /// `--nic-firmware`: the NIC cores that run the engine's firmware, stopped in `Drop` after
    /// the drain and before any device memory is freed.
    nic: Option<crate::nic::cores::NicCores>,
    /// `--mme-firmware`: the compute MME Engine ARCs running `G2CF_MME_INDIRECT_V1`, restored to
    /// `MODE_PASSTHROUGH` in `Drop` after the drain and before any device memory is freed.
    mme: Option<crate::mme::cores::MmeCores>,
    /// Set by upper layers when an operation fails to confirm stream drainage before teardown.
    undrained: Arc<AtomicBool>,
    /// Optional teardown failure reported to card-handoff callers if drain, release, or destroy
    /// did not complete cleanly.
    teardown_err: Arc<std::sync::Mutex<Option<String>>>,
}

impl HpuDevice {
    /// Initializes SynapseAI, acquires one Intel Gaudi 2 card (with retry loop under transient
    /// driver ENOMEM), and creates the 4 generic streams (`compute`, `compute2`, `h2d`, `d2h`).
    pub fn open_gaudi2(api: Arc<SynapseApi>) -> Result<Self, SynapseError> {
        Self::open_gaudi2_with_teardown(api, None)
    }

    /// Initializes SynapseAI and opens a Gaudi 2 device with an optional shared teardown-status
    /// slot installed from the start so partial-open cleanup failures (failed `synDeviceRelease` /
    /// `synDestroy` on acquire or stream-creation failure) are always reported to the server.
    pub fn open_gaudi2_with_teardown(
        api: Arc<SynapseApi>,
        teardown_err: Option<Arc<std::sync::Mutex<Option<String>>>>,
    ) -> Result<Self, SynapseError> {
        // an engine inside a card job opens the card only while the lock names its job
        if let Some(why) = crate::live_report::card_lock_refusal() {
            return Err(SynapseError::Guard(why));
        }
        let preflight = super::preflight::run_startup_preflight();
        if preflight.blocks_open() {
            return Err(SynapseError::Guard(preflight.blocking_message()));
        }
        for warn in preflight.warning_lines() {
            eprintln!("[preflight] WARN: {warn}");
        }

        gaudium_base::before_a_card().map_err(SynapseError::Guard)?;
        // Keep the opening PID visible even while acquisition and firmware startup block.
        let live = Arc::new(crate::live_report::LiveReporter::for_device_open());
        let teardown_slot = teardown_err.unwrap_or_else(|| Arc::new(std::sync::Mutex::new(None)));
        let mut guard = DeviceGuard::new();
        // SAFETY: First Synapse lifecycle call.
        syn_check("synInitialize", unsafe { (api.syn_initialize)() })?;
        if let Err(e) = guard.transition(DevEvent::EvSynInit) {
            finish_partial_open_cleanup(
                &[],
                |_| Ok(()),
                || Ok(()),
                || syn_check("synDestroy", unsafe { (api.syn_destroy)() }),
                &teardown_slot,
            );
            return Err(SynapseError::Guard(format!("{e:?}")));
        }

        let retries: usize = std::env::var("GAUDIUM_ACQUIRE_RETRIES")
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or(10)
            .max(1);

        let mut dev_id: SynDeviceId = 0;
        let mut last_st = 0;
        for attempt in 0..retries {
            // SAFETY: Valid output pointer and `SynDeviceType::Gaudi2`.
            last_st = unsafe {
                (api.syn_device_acquire_by_type)(&mut dev_id, SynDeviceType::Gaudi2 as u32)
            };
            if last_st == SYN_SUCCESS {
                break;
            }
            if attempt + 1 < retries {
                thread::sleep(Duration::from_secs(2));
            }
        }
        if last_st != SYN_SUCCESS {
            finish_partial_open_cleanup(
                &[],
                |_| Ok(()),
                || Ok(()),
                || syn_check("synDestroy", unsafe { (api.syn_destroy)() }),
                &teardown_slot,
            );
            let diag = super::preflight::run_acquire_failure_preflight();
            if let Some(hint) = diag.acquire_failure_hint() {
                eprintln!("[preflight] acquire failure diagnosis: {hint}");
                return Err(SynapseError::StatusWithHint {
                    op: "synDeviceAcquireByDeviceType(Gaudi2)",
                    code: last_st,
                    hint,
                });
            }
            return Err(SynapseError::Status {
                op: "synDeviceAcquireByDeviceType(Gaudi2)",
                code: last_st,
            });
        }
        let abort_acquired = |streams: &[SynStreamHandle]| {
            finish_partial_open_cleanup(
                streams,
                |s| syn_check("synStreamDestroy", unsafe { (api.syn_stream_destroy)(s) }),
                || syn_check("synDeviceRelease", unsafe { (api.syn_device_release)(dev_id) }),
                || syn_check("synDestroy", unsafe { (api.syn_destroy)() }),
                &teardown_slot,
            );
        };
        if let Err(e) = guard.transition(DevEvent::EvDevAcquire) {
            abort_acquired(&[]);
            return Err(SynapseError::Guard(format!("{e:?}")));
        }

        let mut created_streams: Vec<SynStreamHandle> = Vec::with_capacity(4);
        let mut create_stream = |label: &'static str| -> Result<SynStreamHandle, SynapseError> {
            let mut h: SynStreamHandle = std::ptr::null_mut();
            // SAFETY: Device is acquired; valid output pointer.
            syn_check(label, unsafe {
                (api.syn_stream_create_generic)(&mut h, dev_id, 0)
            })?;
            created_streams.push(h);
            Ok(h)
        };

        let compute = match create_stream("synStreamCreateGeneric(compute)") {
            Ok(h) => h,
            Err(e) => {
                abort_acquired(&created_streams);
                return Err(e);
            }
        };
        let compute2 = match create_stream("synStreamCreateGeneric(compute2)") {
            Ok(h) => h,
            Err(e) => {
                abort_acquired(&created_streams);
                return Err(e);
            }
        };
        let h2d = match create_stream("synStreamCreateGeneric(h2d)") {
            Ok(h) => h,
            Err(e) => {
                abort_acquired(&created_streams);
                return Err(e);
            }
        };
        let d2h = match create_stream("synStreamCreateGeneric(d2h)") {
            Ok(h) => h,
            Err(e) => {
                abort_acquired(&created_streams);
                return Err(e);
            }
        };

        if let Err(e) = guard.transition(DevEvent::EvStreamsCreate) {
            abort_acquired(&created_streams);
            return Err(SynapseError::Guard(format!("{e:?}")));
        }

        // The runtime replaces the signal dispositions while initializing; a signal it handles
        // terminates in-flight API calls (`synSynapseTerminated`) instead of letting the engine
        // stop between synced launches, and its handler can crash or hang the process (see
        // `signals`). Put the engine's dispositions back.
        crate::signals::reassert();

        // after the runtime made its own mappings of the device; off unless the flag was given
        let flight = super::flight_recorder::start_for_device();
        // the cores the runtime just started with the engine's firmware; off unless the flag was given
        let nic = crate::nic::cores::start_for_device();
        let mut device = Self {
            live,
            api,
            guard,
            dev_id,
            compute,
            compute2,
            h2d,
            d2h,
            extra: Vec::new(),
            ledger: HbmLedgerGuard::new(),
            allocs: Vec::new(),
            shared_ws_addr: 0,
            shared_ws_size: 0,
            open: Arc::new(AtomicBool::new(true)),
            net_edma: None,
            flight,
            nic,
            mme: None,
            undrained: Arc::new(AtomicBool::new(false)),
            teardown_err: teardown_slot,
        };
        // TODO(rusty-bends-overhaul): No model may launch on an unverified requested MME pair.
        // Arm normal drain and teardown before probing, including on models
        // which use the MME entirely in passthrough.
        device.mme = crate::mme::cores::start_for_device()
            .map_err(|e| SynapseError::Guard(format!("--mme-firmware: {e}")))?;
        Ok(device)
    }
}
