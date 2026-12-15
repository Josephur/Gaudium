//! Verified RAII Intel Gaudi 2 device, stream, HBM allocator (`AllocGuard`), arena, and DMA shell.
//!
//! Every lifecycle transition delegates to `core::lifecycle::DeviceGuard` (proven in Bend 2),
//! every HBM allocation is accounted in `core::hbm::HbmLedgerGuard`, and `Drop` ALWAYS drains
//! all streams before releasing the device (`AGENTS.md` §8).

use std::ffi::c_void;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::thread;
use std::time::Duration;

use crate::core::gemma4::HostPinGuard;
use crate::core::hbm::{check_hbm_fit, usable_hbm_bytes, HbmLedgerGuard};
use crate::core::lifecycle::DeviceGuard;
use crate::core::shapes::align_up_safe;
use crate::synapse::ffi::{
    syn_check, SynDeviceId, SynDeviceType, SynDmaDir, SynEventHandle, SynStatus, SynStreamHandle,
    SynapseApi, SynapseError, SYN_SUCCESS,
};
use crate::verified::{DevEvent, HbmCat};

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
    pub(crate) live: Arc<crate::live_report::LiveReporter>,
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

    /// Shared teardown status slot populated if [`Drop`] cannot confirm clean device teardown.
    pub fn teardown_status_handle(&self) -> Arc<std::sync::Mutex<Option<String>>> {
        Arc::clone(&self.teardown_err)
    }

    /// Marks that an upper layer observed unconfirmed stream drainage, preventing `Drop` from
    /// freeing HBM allocations or destroying streams ahead of `synDeviceRelease`.
    pub fn mark_undrained(&self) {
        self.undrained.store(true, Ordering::Release);
    }

    /// Returns whether an upper layer flagged unconfirmed stream drainage on this device.
    pub fn is_undrained(&self) -> bool {
        self.undrained.load(Ordering::Acquire)
    }

    /// Shared handle to this device's sticky undrained flag (e.g. for async staging rings whose
    /// `Drop` may run after `sync_stream` failures).
    pub fn undrained_flag(&self) -> Arc<AtomicBool> {
        Arc::clone(&self.undrained)
    }

    /// The NIC cores that run the engine's firmware (`--nic-firmware`), if any answered.
    pub fn nic_cores(&self) -> Option<&crate::nic::cores::NicCores> {
        self.nic.as_ref()
    }

    /// The MME compute Engine ARCs running `G2CF_MME_INDIRECT_V1` (`--mme-firmware`), if both
    /// `ARC31` and `ARC32` answered verification.
    pub fn mme_cores(&self) -> Option<&crate::mme::cores::MmeCores> {
        self.mme.as_ref()
    }

    /// Whether this device is still open, for a holder of host memory that is mapped for it
    /// and may be dropped before or after it.
    pub fn open_flag(&self) -> Arc<AtomicBool> {
        Arc::clone(&self.open)
    }

    pub fn api(&self) -> &Arc<SynapseApi> {
        &self.api
    }

    /// Opens the transport on the idle network DMA engines and settles it with three trial
    /// copies from `scratch_src` to `scratch_dst` (two device ranges of at least
    /// [`super::net_edma::TRIAL_BYTES`]`[2]` bytes plus 4 KiB that nothing else uses yet), each
    /// compared byte for byte with what was put in the source, with the bytes after the
    /// destination checked untouched. Returns the completion signals of one command. On an
    /// `Err` the device copies the ordinary way; a transport that died with a command possibly
    /// running stays with the device, so that no device memory is freed under it.
    pub fn enable_net_edma(
        &mut self,
        scratch_src: u64,
        scratch_dst: u64,
        verbose: bool,
    ) -> Result<u64, String> {
        use super::net_edma::{NetEdma, TRIAL_BYTES};
        self.guard
            .check_dma()
            .map_err(|e| format!("device copies are not allowed now: {e:?}"))?;
        self.sync_all().map_err(|e| format!("drain before the trial copies: {e}"))?;
        let fd = super::flight_recorder::find_device_fd()
            .ok_or_else(|| "the card's device file is not open exactly once".to_string())?;
        let mut t = NetEdma::open(super::comm_layer::is_off(), fd, verbose)?;
        const GUARD: usize = 4096;
        let seed = std::cell::Cell::new(0x9e37_79b9_7f4a_7c15u64);
        let pattern = std::cell::RefCell::new(Vec::<u8>::new());
        let res = {
            let dev: &HpuDevice = self;
            let mut prepare = |bytes: u64| -> Result<(), String> {
                let mut pattern = pattern.borrow_mut();
                pattern.clear();
                pattern.reserve(bytes as usize + 8);
                let mut x = seed.get();
                while (pattern.len() as u64) < bytes {
                    // (every bit pattern, also NaNs and denormals of a 32-bit float)
                    x ^= x << 13;
                    x ^= x >> 7;
                    x ^= x << 17;
                    pattern.extend_from_slice(&x.to_le_bytes());
                }
                seed.set(x);
                pattern.truncate(bytes as usize);
                dev.copy_h2d_sync(&pattern, scratch_src)
                    .map_err(|e| format!("fill the source: {e}"))?;
                let poison = vec![0xa5u8; bytes as usize + GUARD];
                dev.copy_h2d_sync(&poison, scratch_dst)
                    .map_err(|e| format!("poison the destination: {e}"))
            };
            let mut check = |bytes: u64| -> Result<(), String> {
                let mut got = vec![0u8; bytes as usize + GUARD];
                dev.copy_d2h_sync(scratch_dst, &mut got)
                    .map_err(|e| format!("read the destination back: {e}"))?;
                if got[..bytes as usize] != pattern.borrow()[..] {
                    return Err("the destination differs from the source".into());
                }
                if got[bytes as usize..].iter().any(|&b| b != 0xa5) {
                    return Err("bytes after the destination were written".into());
                }
                Ok(())
            };
            t.settle(scratch_src, scratch_dst, &mut prepare, &mut check)
        };
        match res {
            Ok(n) => {
                if verbose {
                    eprintln!(
                        "[gaudium] network engines: {n} completion signals per command, settled by trial copies of {TRIAL_BYTES:?} bytes (data and guard checked)"
                    );
                }
                self.net_edma = Some(t);
                Ok(n)
            }
            Err(e) => {
                if !t.may_free() {
                    self.net_edma = Some(t);
                }
                Err(e.to_string())
            }
        }
    }

    /// Whether copies go to the network DMA engines now.
    pub fn net_edma_usable(&self) -> bool {
        self.net_edma.as_ref().is_some_and(|t| t.usable())
    }

    /// `Some(reason)` when the network-engine transport died with a copy possibly still
    /// running: device memory that copy may write is not to be trusted or reused, and the
    /// device frees none of it before the card is released.
    pub fn net_edma_live_dead(&self) -> Option<&str> {
        self.net_edma
            .as_ref()
            .filter(|t| !t.may_free())
            .map(|t| t.why_dead())
    }

    /// Copies every `(source, destination, bytes)` device range and returns when all of it is on
    /// the device: on the network DMA engines when `edma` is asked for and the transport is in
    /// use and takes every range, else as ordinary device-to-device copies on the compute
    /// stream. Everything queued on the device's streams is drained first (what the ranges are
    /// read from may have been written by a launch).
    pub fn hbm_copy(
        &mut self,
        ranges: &[(u64, u64, u64)],
        edma: bool,
    ) -> Result<HbmCopyStats, SynapseError> {
        use super::net_edma::EdmaError;
        self.guard
            .check_dma()
            .map_err(|e| SynapseError::Guard(format!("device copy refused: {e:?}")))?;
        if let Some(why) = self.net_edma_live_dead() {
            return Err(SynapseError::Guard(format!(
                "device copy refused: an earlier copy on the network engines may still be running ({why})"
            )));
        }
        let t0 = std::time::Instant::now();
        self.sync_all()?;
        let bytes: u64 = ranges.iter().map(|r| r.2).sum();
        let mut st = HbmCopyStats {
            bytes,
            ranges: ranges.len() as u64,
            ..HbmCopyStats::default()
        };
        st.drain_s = t0.elapsed().as_secs_f64();
        if edma {
            if let Some(t) = self.net_edma.as_mut().filter(|t| t.usable()) {
                match t.copy(ranges) {
                    Ok(e) => {
                        st.edma = true;
                        st.commands = e.commands;
                        st.submit_s = e.encode_s;
                        st.wait_s = e.wait_s;
                        st.wall_s = t0.elapsed().as_secs_f64();
                        return Ok(st);
                    }
                    // nothing was submitted: the ordinary path below takes the whole copy
                    Err(EdmaError::Refused(_)) | Err(EdmaError::Dead(_)) => {}
                    Err(e @ EdmaError::Died { live: false, .. }) => {
                        // nothing is in flight; this copy is made the ordinary way, and so is
                        // every later one
                        eprintln!("[gaudium] {e}; device copies go the ordinary way from now on");
                    }
                    Err(e @ EdmaError::Died { live: true, .. }) => {
                        return Err(SynapseError::Guard(e.to_string()));
                    }
                }
            }
        }
        let t1 = std::time::Instant::now();
        let queued = ranges
            .iter()
            .try_for_each(|&(src, dst, n)| self.copy_d2d_compute(src, n, dst));
        st.submit_s = t1.elapsed().as_secs_f64();
        // earlier ranges may be queued even if a later one was refused
        let t2 = std::time::Instant::now();
        // SAFETY: the compute stream is owned by `self`.
        let drained = unsafe { self.sync_stream(self.compute) };
        st.wait_s = t2.elapsed().as_secs_f64();
        st.commands = ranges.len() as u64;
        st.wall_s = t0.elapsed().as_secs_f64();
        queued.and(drained).map(|()| st)
    }

    pub fn device_id(&self) -> SynDeviceId {
        self.dev_id
    }

    pub fn guard(&self) -> &DeviceGuard {
        &self.guard
    }

    pub fn ledger(&self) -> &HbmLedgerGuard {
        &self.ledger
    }

    pub fn compute_stream(&self) -> SynStreamHandle {
        self.compute
    }

    pub fn compute2_stream(&self) -> SynStreamHandle {
        self.compute2
    }

    pub fn h2d_stream(&self) -> SynStreamHandle {
        self.h2d
    }

    /// Makes one more generic stream, for a component that copies on its own (a thread of its
    /// own, for one): it is synchronized with the others in [`Self::sync_all`] and
    /// [`Self::drain_all`] and destroyed with the device.
    pub fn create_stream(&mut self, label: &'static str) -> Result<SynStreamHandle, SynapseError> {
        let mut h: SynStreamHandle = std::ptr::null_mut();
        // SAFETY: the device is acquired (it is open for as long as `self` lives); valid output
        // pointer.
        syn_check(label, unsafe {
            (self.api.syn_stream_create_generic)(&mut h, self.dev_id, 0)
        })?;
        self.extra.push(h);
        Ok(h)
    }

    pub fn d2h_stream(&self) -> SynStreamHandle {
        self.d2h
    }

    pub fn shared_workspace(&self) -> (u64, u64) {
        (self.shared_ws_addr, self.shared_ws_size)
    }

    /// Queries `(free_bytes, total_bytes)` of HBM on this Gaudi 2 card.
    pub fn memory_info(&self) -> Result<(u64, u64), SynapseError> {
        let (mut free, mut total) = (0u64, 0u64);
        // SAFETY: Device is open; valid output pointers.
        syn_check("synDeviceGetMemoryInfo", unsafe {
            (self.api.syn_device_get_memory_info)(self.dev_id, &mut free, &mut total)
        })?;
        Ok((free, total))
    }

    /// Verifies a planned byte total against actual card HBM using verified `core::hbm`.
    pub fn check_plan_fits(
        &self,
        planned_bytes: u64,
        spare_bytes: u64,
    ) -> Result<u64, SynapseError> {
        let (free, total) = self.memory_info()?;
        let driver_used = total.saturating_sub(free);
        let usable = usable_hbm_bytes(total, driver_used, spare_bytes);
        check_hbm_fit(planned_bytes, usable).map_err(|e| SynapseError::Guard(format!("{e:?}")))
    }

    /// Allocates device HBM memory ONLY while `DeviceGuard` permits allocation (before `seal`).
    pub fn dmalloc(
        &mut self,
        bytes: u64,
        category: HbmCat,
        label: impl Into<String>,
    ) -> Result<u64, SynapseError> {
        self.guard
            .check_alloc()
            .map_err(|e| SynapseError::Guard(format!("dmalloc refused: {e:?}")))?;
        let label = label.into();
        let mut addr = 0u64;
        // SAFETY: Device is open & unsealed; valid output pointer.
        syn_check("synDeviceMalloc", unsafe {
            (self.api.syn_device_malloc)(self.dev_id, bytes, 0, 0, &mut addr)
        })?;
        self.ledger.record(category, bytes);
        self.allocs.push(HbmAllocRecord {
            addr,
            bytes,
            category,
            label,
        });
        Ok(addr)
    }

    /// Allocates a contiguous HBM arena before sealing.
    pub fn alloc_arena(
        &mut self,
        bytes: u64,
        category: HbmCat,
        label: impl Into<String>,
    ) -> Result<HbmArena, SynapseError> {
        let base = self.dmalloc(bytes, category, label)?;
        Ok(HbmArena::new(base, bytes))
    }

    /// Allocates the one shared recipe workspace (if `ws_bytes > 0`) and seals `AllocGuard`.
    /// After this returns, `dmalloc` is permanently refused and recipe launches are enabled!
    pub fn seal_with_shared_workspace(&mut self, ws_bytes: u64) -> Result<(), SynapseError> {
        if ws_bytes > 0 {
            let addr = self.dmalloc(ws_bytes, HbmCat::CatScratch, "shared_recipe_workspace")?;
            self.shared_ws_addr = addr;
            self.shared_ws_size = ws_bytes;
        }
        self.guard
            .transition(DevEvent::EvSealAlloc)
            .map_err(|e| SynapseError::Guard(format!("seal failed: {e:?}")))?;
        Ok(())
    }

    pub fn is_sealed(&self) -> bool {
        self.guard.check_alloc().is_err() && self.guard.check_launch().is_ok()
    }

    /// Synchronizes a single stream. Marks the device undrained if synchronization fails so
    /// subsequent launches are refused and teardown preserves any resources streams may reference.
    ///
    /// # Safety
    /// `stream` must be a live stream handle belonging to this `HpuDevice`.
    pub unsafe fn sync_stream(&self, stream: SynStreamHandle) -> Result<(), SynapseError> {
        // `--busy-wait`: the query call is polled first; the blocking call follows in every
        // case and its status is the wait's
        let query = self.api.syn_stream_query.map(|q| {
            // SAFETY: the caller's stream, as for the blocking call below.
            move || unsafe { q(stream) }
        });
        let st = super::wait_poll::wait(
            self.is_undrained(),
            query.as_ref().map(|q| q as &dyn Fn() -> SynStatus),
            // SAFETY: Caller supplies a valid stream owned by this device.
            || unsafe { (self.api.syn_stream_synchronize)(stream) },
        );
        let res = syn_check("synStreamSynchronize", st);
        if res.is_err() {
            self.mark_undrained();
        }
        res
    }

    /// Synchronizes all device streams (`compute`, `compute2`, `h2d`, `d2h`, and `extra`).
    /// Attempts every non-null stream without short-circuiting so callers draining after an error
    /// do not skip later streams, returning the first failure encountered.
    pub fn sync_all(&self) -> Result<(), SynapseError> {
        let mut first_err: Option<SynapseError> = None;
        for s in [self.compute, self.compute2, self.h2d, self.d2h]
            .into_iter()
            .chain(self.extra.iter().copied())
        {
            if !s.is_null() {
                // SAFETY: Streams are owned by `self` and alive until `Drop`.
                if let Err(e) = unsafe { self.sync_stream(s) } {
                    first_err.get_or_insert(e);
                }
            }
        }
        match first_err {
            Some(e) => Err(e),
            None => Ok(()),
        }
    }

    /// Synchronizes `stream` after at least one DMA or memset op was accepted onto it. If sync
    /// fails, marks the device undrained so teardown skips `synDeviceFree` and `synStreamDestroy`
    /// while any still-queued DMA may touch device or pinned host memory.
    fn sync_accepted_dma(&self, stream: SynStreamHandle) -> Result<(), SynapseError> {
        // SAFETY: `stream` is owned by `self`.
        let res = unsafe { self.sync_stream(stream) };
        if res.is_err() {
            self.mark_undrained();
        }
        res
    }

    /// Synchronizes `stream` after an accepted DMA op using `buf`, marking both the device
    /// undrained and `buf` leaked on sync failure so `Drop` never calls `synHostFree` while an
    /// unconfirmed transfer may still reference the buffer.
    fn sync_pinned_dma(&self, stream: SynStreamHandle, buf: &PinnedBuf) -> Result<(), SynapseError> {
        let res = self.sync_accepted_dma(stream);
        if res.is_err() {
            buf.mark_leaked_for_device_teardown();
        }
        res
    }

    /// Synchronizes `stream` after an accepted temporary DMA copy using raw staging allocation
    /// `stage`, freeing `stage` only when synchronization confirms the transfer finished. On sync
    /// failure, marks the device undrained and leaves `stage` pinned until context teardown.
    fn finish_temp_dma_sync(
        &self,
        stream: SynStreamHandle,
        stage: *mut c_void,
    ) -> Result<(), SynapseError> {
        self.sync_accepted_dma(stream)?;
        // SAFETY: Synchronization succeeded, so DMA no longer references `stage`.
        unsafe {
            (self.api.syn_host_free)(self.dev_id, stage, 0);
        }
        Ok(())
    }

    /// Maps host memory extents atomically for DMA using verified `HostPinGuard` (rolls back ALL
    /// already-mapped extents if any single `synHostMap` fails!). Each extent's pin runs under the
    /// stall watchdog ([`super::pin_watch`]); `what` names the region in its reports.
    ///
    /// # Safety
    /// `[base, base + sum(extents))` must point to valid, allocated host memory that remains
    /// live until unmapped via [`Self::host_unmap_extents`].
    pub unsafe fn host_map_extents(
        &self,
        base: *const u8,
        extents: &[u64],
        what: &str,
    ) -> Result<Vec<(*const u8, u64)>, SynapseError> {
        let mut watch = super::pin_watch::Watch::new(what);
        let count = extents.iter().filter(|&&sz| sz > 0).count();
        let mut pinned = 0usize;
        let mut pin = HostPinGuard::new();
        let mut mapped: Vec<(*const u8, u64)> = Vec::with_capacity(extents.len());
        let mut offset = 0usize;
        let last_nonzero = extents.iter().rposition(|&sz| sz > 0);
        for (i, &sz) in extents.iter().enumerate() {
            if sz == 0 {
                continue;
            }
            // SAFETY: Caller guarantees `[base, base + sum(extents))` is valid host memory.
            let ptr = unsafe { base.add(offset) };
            let st = watch.pin(pinned, count, sz, || unsafe {
                (self.api.syn_host_map)(self.dev_id, sz, ptr as *const c_void)
            });
            pinned += 1;
            if st != SYN_SUCCESS {
                pin.rollback();
                self.host_unmap_extents(&mapped);
                return Err(SynapseError::Status {
                    op: "synHostMap",
                    code: st,
                });
            }
            if let Err(e) = pin.record_extent(Some(i) == last_nonzero) {
                pin.rollback();
                unsafe {
                    (self.api.syn_host_unmap)(self.dev_id, ptr as *const c_void);
                }
                self.host_unmap_extents(&mapped);
                return Err(SynapseError::Guard(format!("{e:?}")));
            }
            mapped.push((ptr, sz));
            offset += sz as usize;
        }
        if !mapped.is_empty() && !pin.is_usable() {
            pin.rollback();
            self.host_unmap_extents(&mapped);
            return Err(SynapseError::Guard(
                "host pin guard not usable after mapping extents".into(),
            ));
        }
        Ok(mapped)
    }

    pub fn host_unmap_extents(&self, mapped: &[(*const u8, u64)]) {
        for &(ptr, _) in mapped {
            // SAFETY: Matches pointers previously mapped via `host_map_extents`.
            unsafe {
                (self.api.syn_host_unmap)(self.dev_id, ptr as *const c_void);
            }
        }
    }

    /// Copies bytes from host memory to device HBM via a Synapse-pinned host staging buffer (blocking).
    pub fn copy_h2d_sync(&self, src: &[u8], dst_hbm: u64) -> Result<(), SynapseError> {
        self.guard
            .check_dma()
            .map_err(|e| SynapseError::Guard(format!("h2d refused: {e:?}")))?;
        if src.is_empty() {
            return Ok(());
        }
        let mut stage: *mut c_void = std::ptr::null_mut();
        // SAFETY: Valid device & byte size.
        syn_check("synHostMalloc", unsafe {
            (self.api.syn_host_malloc)(self.dev_id, src.len() as u64, 0, &mut stage)
        })?;
        // SAFETY: `stage` is valid writable pinned memory of `src.len()` bytes.
        unsafe {
            std::ptr::copy_nonoverlapping(src.as_ptr(), stage as *mut u8, src.len());
        }
        let enq_res = syn_check("synMemCopyAsync(H2D)", unsafe {
            (self.api.syn_mem_copy_async)(
                self.h2d,
                stage as u64,
                src.len() as u64,
                dst_hbm,
                SynDmaDir::HostToDram as u32,
            )
        });
        if let Err(e) = enq_res {
            // SAFETY: Enqueue was rejected; no DMA references `stage`.
            unsafe {
                (self.api.syn_host_free)(self.dev_id, stage, 0);
            }
            return Err(e);
        }
        self.finish_temp_dma_sync(self.h2d, stage)
    }

    /// Copies bytes from device HBM to host memory via a Synapse-pinned host staging buffer (blocking).
    pub fn copy_d2h_sync(&self, src_hbm: u64, dst: &mut [u8]) -> Result<(), SynapseError> {
        self.guard
            .check_dma()
            .map_err(|e| SynapseError::Guard(format!("d2h refused: {e:?}")))?;
        if dst.is_empty() {
            return Ok(());
        }
        let mut stage: *mut c_void = std::ptr::null_mut();
        syn_check("synHostMalloc", unsafe {
            (self.api.syn_host_malloc)(self.dev_id, dst.len() as u64, 0, &mut stage)
        })?;
        let enq_res = syn_check("synMemCopyAsync(D2H)", unsafe {
            (self.api.syn_mem_copy_async)(
                self.d2h,
                src_hbm,
                dst.len() as u64,
                stage as u64,
                SynDmaDir::DramToHost as u32,
            )
        });
        if let Err(e) = enq_res {
            // SAFETY: Enqueue was rejected; no DMA references `stage`.
            unsafe {
                (self.api.syn_host_free)(self.dev_id, stage, 0);
            }
            return Err(e);
        }
        self.sync_accepted_dma(self.d2h)?;
        // SAFETY: Sync completed; `stage` holds `dst.len()` valid bytes and stays pinned until copied.
        unsafe {
            std::ptr::copy_nonoverlapping(stage as *const u8, dst.as_mut_ptr(), dst.len());
            (self.api.syn_host_free)(self.dev_id, stage, 0);
        }
        Ok(())
    }

    /// Allocates a reusable Synapse-pinned host staging buffer (eliminates per-step `synHostMalloc`).
    pub fn alloc_pinned(&self, bytes: usize) -> Result<PinnedBuf, SynapseError> {
        let alloc_bytes = bytes.max(64);
        let mut ptr: *mut c_void = std::ptr::null_mut();
        syn_check("synHostMalloc", unsafe {
            (self.api.syn_host_malloc)(self.dev_id, alloc_bytes as u64, 0, &mut ptr)
        })?;
        Ok(PinnedBuf {
            api: Arc::clone(&self.api),
            dev_id: self.dev_id,
            ptr: ptr as *mut u8,
            len: alloc_bytes,
            leaked: AtomicBool::new(false),
        })
    }

    /// Copies `bytes` from the start of a pinned host buffer to `dst_hbm` (blocking on H2D stream).
    pub fn copy_h2d_pinned_sync(
        &self,
        src: &PinnedBuf,
        bytes: usize,
        dst_hbm: u64,
    ) -> Result<(), SynapseError> {
        self.guard
            .check_dma()
            .map_err(|e| SynapseError::Guard(format!("h2d refused: {e:?}")))?;
        if bytes == 0 {
            return Ok(());
        }
        let cap = src.len();
        if bytes > cap {
            return Err(SynapseError::InvalidArg(format!(
                "copy_h2d_pinned_sync: {bytes} > pinned capacity {cap}",
            )));
        }
        syn_check("synMemCopyAsync(H2D)", unsafe {
            (self.api.syn_mem_copy_async)(
                self.h2d,
                src.ptr as u64,
                bytes as u64,
                dst_hbm,
                SynDmaDir::HostToDram as u32,
            )
        })?;
        self.sync_pinned_dma(self.h2d, src)
    }

    /// Enqueues multiple `(src_offset, bytes, dst_hbm)` H2D transfers from one `PinnedBuf`
    /// back-to-back and synchronizes the H2D stream once. Drains any already-enqueued transfers
    /// on failure; if draining or final sync fails, marks the device undrained and leaks `src` so
    /// dropping it skips `synHostFree`.
    pub fn copy_h2d_pinned_batch_sync(
        &self,
        src: &PinnedBuf,
        transfers: &[(usize, usize, u64)],
    ) -> Result<(), SynapseError> {
        self.guard
            .check_dma()
            .map_err(|e| SynapseError::Guard(format!("h2d refused: {e:?}")))?;
        if transfers.is_empty() {
            return Ok(());
        }
        let cap = src.len();
        for &(off, bytes, _) in transfers {
            if bytes == 0 {
                continue;
            }
            if off.checked_add(bytes).is_none_or(|end| end > cap) {
                return Err(SynapseError::InvalidArg(format!(
                    "copy_h2d_pinned_batch_sync: {}..{} > pinned capacity {cap}",
                    off,
                    off.saturating_add(bytes),
                )));
            }
        }
        let mut enqueued = false;
        for &(off, bytes, dst_hbm) in transfers {
            if bytes == 0 {
                continue;
            }
            if let Err(e) = syn_check("synMemCopyAsync(H2D)", unsafe {
                (self.api.syn_mem_copy_async)(
                    self.h2d,
                    (src.ptr as u64) + (off as u64),
                    bytes as u64,
                    dst_hbm,
                    SynDmaDir::HostToDram as u32,
                )
            }) {
                if enqueued {
                    if let Err(se) = self.sync_pinned_dma(self.h2d, src) {
                        return Err(SynapseError::Guard(format!(
                            "copy_h2d_pinned_batch_sync failed ({e}); H2D drain also failed ({se})"
                        )));
                    }
                }
                return Err(e);
            }
            enqueued = true;
        }
        if enqueued {
            self.sync_pinned_dma(self.h2d, src)
        } else {
            Ok(())
        }
    }

    /// Enqueues one H2D transfer of `bytes` at `src_off` of a pinned buffer, NOT synchronized:
    /// the buffer range must stay untouched until the H2D stream (or an event recorded on it
    /// after this call) is synchronized.
    pub fn enqueue_h2d_pinned(
        &self,
        src: &PinnedBuf,
        src_off: usize,
        bytes: usize,
        dst_hbm: u64,
    ) -> Result<(), SynapseError> {
        self.guard
            .check_dma()
            .map_err(|e| SynapseError::Guard(format!("h2d refused: {e:?}")))?;
        if bytes == 0 {
            return Ok(());
        }
        let cap = src.len();
        if src_off.checked_add(bytes).is_none_or(|end| end > cap) {
            return Err(SynapseError::InvalidArg(format!(
                "enqueue_h2d_pinned: {}..{} > pinned capacity {cap}",
                src_off,
                src_off.saturating_add(bytes),
            )));
        }
        syn_check("synMemCopyAsync(H2D)", unsafe {
            (self.api.syn_mem_copy_async)(
                self.h2d,
                (src.ptr as u64) + (src_off as u64),
                bytes as u64,
                dst_hbm,
                SynDmaDir::HostToDram as u32,
            )
        })
    }

    /// Enqueues one host-to-device transfer of `bytes` from mapped host memory, NOT
    /// synchronised: the host range must stay untouched until the H2D stream (or an event
    /// recorded on it after this call) is synchronised.
    ///
    /// # Safety
    /// `[src, src + bytes)` must lie inside host memory mapped for this device (`synHostMalloc`
    /// or `synHostMap`) that stays mapped until the transfer has completed.
    pub unsafe fn enqueue_h2d_raw(
        &self,
        src: *const u8,
        bytes: u64,
        dst_hbm: u64,
    ) -> Result<(), SynapseError> {
        self.guard
            .check_dma()
            .map_err(|e| SynapseError::Guard(format!("h2d refused: {e:?}")))?;
        if bytes == 0 {
            return Ok(());
        }
        syn_check("synMemCopyAsync(H2D)", unsafe {
            (self.api.syn_mem_copy_async)(
                self.h2d,
                src as u64,
                bytes,
                dst_hbm,
                SynDmaDir::HostToDram as u32,
            )
        })
    }

    /// Enqueues one device-to-host transfer of `bytes` into mapped host memory, NOT
    /// synchronised: the host range holds the bytes only once the D2H stream (or an event
    /// recorded on it after this call) is synchronised.
    ///
    /// # Safety
    /// `[dst, dst + bytes)` must lie inside host memory mapped for this device (`synHostMalloc`
    /// or `synHostMap`) that stays mapped until the transfer has completed.
    pub unsafe fn enqueue_d2h_raw(
        &self,
        src_hbm: u64,
        bytes: u64,
        dst: *mut u8,
    ) -> Result<(), SynapseError> {
        self.guard
            .check_dma()
            .map_err(|e| SynapseError::Guard(format!("d2h refused: {e:?}")))?;
        if bytes == 0 {
            return Ok(());
        }
        syn_check("synMemCopyAsync(D2H)", unsafe {
            (self.api.syn_mem_copy_async)(
                self.d2h,
                src_hbm,
                bytes,
                dst as u64,
                SynDmaDir::DramToHost as u32,
            )
        })
    }

    /// Copies `bytes` from `src_hbm` into the start of a pinned host buffer (blocking on D2H stream).
    pub fn copy_d2h_pinned_sync(
        &self,
        src_hbm: u64,
        dst: &mut PinnedBuf,
        bytes: usize,
    ) -> Result<(), SynapseError> {
        self.guard
            .check_dma()
            .map_err(|e| SynapseError::Guard(format!("d2h refused: {e:?}")))?;
        if bytes == 0 {
            return Ok(());
        }
        let cap = dst.len();
        if bytes > cap {
            return Err(SynapseError::InvalidArg(format!(
                "copy_d2h_pinned_sync: {bytes} > pinned capacity {cap}",
            )));
        }
        syn_check("synMemCopyAsync(D2H)", unsafe {
            (self.api.syn_mem_copy_async)(
                self.d2h,
                src_hbm,
                bytes as u64,
                dst.ptr as u64,
                SynDmaDir::DramToHost as u32,
            )
        })?;
        self.sync_pinned_dma(self.d2h, dst)
    }

    /// Enqueues a batch of host-to-device transfers from `src` directly on the compute stream,
    /// ordered ahead of subsequent recipe launches without a host synchronisation barrier.
    ///
    /// On `Ok(())`, `src` must remain live and unmodified until `self.compute` (or an event
    /// recorded on `self.compute` after this call) has synchronized. On `Err(_)`, if any
    /// transfer was already enqueued, this drains `self.compute` before returning (and marks
    /// `src` leaked until device teardown alongside marking the device undrained if that
    /// drain fails).
    pub fn enqueue_h2d_compute_batch(
        &self,
        src: &PinnedBuf,
        xfers: &[(usize, usize, u64)],
    ) -> Result<(), SynapseError> {
        self.guard
            .check_dma()
            .map_err(|e| SynapseError::Guard(format!("h2d refused: {e:?}")))?;
        let cap = src.len();
        for &(off, bytes, _) in xfers {
            if bytes == 0 {
                continue;
            }
            if off.checked_add(bytes).is_none_or(|end| end > cap) {
                return Err(SynapseError::InvalidArg(format!(
                    "enqueue_h2d_compute_batch: {bytes} bytes at {off} > pinned capacity {cap}",
                )));
            }
        }
        let mut enqueued = false;
        for &(off, bytes, dst_hbm) in xfers {
            if bytes == 0 {
                continue;
            }
            if let Err(e) = syn_check("synMemCopyAsync(H2D compute)", unsafe {
                (self.api.syn_mem_copy_async)(
                    self.compute,
                    (src.ptr as u64) + (off as u64),
                    bytes as u64,
                    dst_hbm,
                    SynDmaDir::HostToDram as u32,
                )
            }) {
                if enqueued {
                    if let Err(se) = self.sync_pinned_dma(self.compute, src) {
                        return Err(SynapseError::Guard(format!(
                            "enqueue_h2d_compute_batch failed ({e}); compute drain also failed ({se})"
                        )));
                    }
                }
                return Err(e);
            }
            enqueued = true;
        }
        Ok(())
    }

    /// Enqueues a device-to-host copy of `bytes` from `src_hbm` into `dst[dst_off..]` on the
    /// compute stream, ordered with the recipe launches of that stream: it reads what the launch
    /// enqueued before it wrote, and a launch enqueued after it writes only once it is done. NOT
    /// synchronised: the bytes are in `dst` once the compute stream (or an event recorded on it
    /// after this call) is synchronised, and `dst` must not be read or dropped before then.
    pub fn enqueue_d2h_compute(
        &self,
        src_hbm: u64,
        bytes: usize,
        dst: &mut PinnedBuf,
        dst_off: usize,
    ) -> Result<(), SynapseError> {
        self.guard
            .check_dma()
            .map_err(|e| SynapseError::Guard(format!("d2h refused: {e:?}")))?;
        if bytes == 0 {
            return Ok(());
        }
        let cap = dst.len();
        if dst_off.checked_add(bytes).is_none_or(|end| end > cap) {
            return Err(SynapseError::InvalidArg(format!(
                "enqueue_d2h_compute: {bytes} bytes at {dst_off} > pinned capacity {cap}",
            )));
        }
        syn_check("synMemCopyAsync(D2H, compute)", unsafe {
            (self.api.syn_mem_copy_async)(
                self.compute,
                src_hbm,
                bytes as u64,
                dst.ptr.add(dst_off) as u64,
                SynDmaDir::DramToHost as u32,
            )
        })
    }

    /// Enqueues an HBM -> HBM copy on the compute stream, ordered with the recipe launches of
    /// that stream. NOT synchronized: the caller syncs the compute stream like after a launch.
    pub fn copy_d2d_compute(
        &self,
        src_hbm: u64,
        bytes: u64,
        dst_hbm: u64,
    ) -> Result<(), SynapseError> {
        self.guard
            .check_dma()
            .map_err(|e| SynapseError::Guard(format!("d2d refused: {e:?}")))?;
        if bytes == 0 {
            return Ok(());
        }
        syn_check("synMemCopyAsync(D2D)", unsafe {
            (self.api.syn_mem_copy_async)(
                self.compute,
                src_hbm,
                bytes,
                dst_hbm,
                SynDmaDir::DramToDram as u32,
            )
        })
    }

    /// Uploads an arbitrarily large host slice to HBM in chunks using one reusable `PinnedBuf`.
    pub fn upload_h2d_chunked(
        &self,
        src: &[u8],
        dst_hbm: u64,
        stage: &mut PinnedBuf,
    ) -> Result<(), SynapseError> {
        if src.is_empty() {
            return Ok(());
        }
        let cap = stage.len();
        if cap == 0 {
            return Err(SynapseError::InvalidArg(
                "upload_h2d_chunked: pinned staging buffer is empty or abandoned".into(),
            ));
        }
        let mut off = 0usize;
        while off < src.len() {
            let n = (src.len() - off).min(cap);
            stage.as_mut_slice()[..n].copy_from_slice(&src[off..off + n]);
            if let Err(e) = self.copy_h2d_pinned_sync(stage, n, dst_hbm + off as u64) {
                if self.is_undrained() {
                    stage.leak_for_device_teardown();
                }
                return Err(e);
            }
            off += n;
        }
        Ok(())
    }

    /// Enqueues a device-side zero fill of `[dst_hbm, dst_hbm + bytes)` on the compute stream
    /// (`synMemsetD32Async`: a DMA engine writes the zeros, nothing crosses the host link), in
    /// pieces of at most 1 GiB. `bytes` must be a multiple of 4. NOT synchronized: the fill is
    /// ordered with the recipe launches of the compute stream, and the caller syncs that stream
    /// when it needs the completion (or an error) before going on.
    pub fn zero_hbm_compute(&self, dst_hbm: u64, bytes: u64) -> Result<(), SynapseError> {
        self.guard
            .check_dma()
            .map_err(|e| SynapseError::Guard(format!("device zero fill refused: {e:?}")))?;
        if !bytes.is_multiple_of(4) {
            return Err(SynapseError::InvalidArg(format!(
                "zero_hbm_compute: {bytes} bytes is not a multiple of 4"
            )));
        }
        const PIECE: u64 = 1 << 30;
        let mut off = 0u64;
        while off < bytes {
            let n = (bytes - off).min(PIECE);
            // SAFETY: the range lies inside a live device allocation of this `HpuDevice`.
            syn_check("synMemsetD32Async", unsafe {
                (self.api.syn_memset_d32_async)(dst_hbm + off, 0, (n / 4) as usize, self.compute)
            })?;
            off += n;
        }
        Ok(())
    }

    /// Zero-fills `bytes` of device HBM on the device ([`Self::zero_hbm_compute`]) and waits for
    /// it. Only a tail of fewer than 4 bytes is written from the pre-zeroed `zero_stage`.
    pub fn zero_hbm_chunked(
        &self,
        dst_hbm: u64,
        bytes: u64,
        zero_stage: &PinnedBuf,
    ) -> Result<(), SynapseError> {
        let body = bytes & !3;
        self.zero_hbm_compute(dst_hbm, body)?;
        self.sync_accepted_dma(self.compute)?;
        if body < bytes {
            self.copy_h2d_pinned_sync(zero_stage, (bytes - body) as usize, dst_hbm + body)?;
        }
        Ok(())
    }

    /// Drains all streams immediately and moves `DeviceGuard` to `DevDraining` (`AGENTS.md` §8).
    /// Attempts every non-null stream without short-circuiting and returns `true` iff all synced.
    pub fn drain_all(&mut self) -> bool {
        self.guard.emergency_drain();
        let mut all_ok = true;
        for s in [self.compute, self.compute2, self.h2d, self.d2h]
            .into_iter()
            .chain(self.extra.iter().copied())
        {
            if !s.is_null() {
                if let Err(e) = syn_check("synStreamSynchronize", unsafe {
                    (self.api.syn_stream_synchronize)(s)
                }) {
                    all_ok = false;
                    eprintln!("[gaudium] warning: HpuDevice::drain_all stream sync failed: {e}");
                }
            }
        }
        all_ok
    }

    pub fn create_event(&self, collect_time: bool) -> Result<DeviceEvent, SynapseError> {
        let mut h: SynEventHandle = std::ptr::null_mut();
        let flags = if collect_time { 1 } else { 0 };
        syn_check("synEventCreate", unsafe {
            (self.api.syn_event_create)(&mut h, self.dev_id, flags)
        })?;
        Ok(DeviceEvent {
            api: Arc::clone(&self.api),
            handle: h,
            dev_undrained: self.undrained_flag(),
        })
    }
}

impl Drop for HpuDevice {
    fn drop(&mut self) {
        // CRITICAL: Drain EVERY stream before freeing HBM or destroying streams/device!
        let drained = self.drain_all();
        // `--busy-wait`: what the waits of this process did so far
        if let Some(line) = super::wait_poll::summary() {
            eprintln!("{line}");
        }
        // nothing is queued: the recorder's read-only mapping goes before anything is freed and
        // before the device is released
        if let Some(f) = self.flight.take() {
            f.stop();
        }
        // the cores put their windows back / return to passthrough and read no more of the memory
        // freed below
        let nic_quiet = self.nic.take().is_none_or(|n| n.stop());
        let mme_quiet = self.mme.take().is_none_or(|m| m.stop());
        let cores_quiet = nic_quiet && mme_quiet;
        // from here on nothing is queued and the streams are about to go
        self.open.store(false, Ordering::Release);
        // The network-engine transport: its ring goes when nothing of it can still be running
        // (its own `Drop`). When a copy of it may still be running or any stream could not drain,
        // neither its ring nor device memory/streams are freed here: releasing/destroying the
        // device below tears down the context in one step instead of unmapping under live DMA.
        let edma_active = !self.net_edma.as_ref().is_none_or(|t| t.may_free());
        let undrained = self.is_undrained();
        let memory_may_go = should_free_device_memory(drained, undrained, edma_active);
        drop(self.net_edma.take());
        if cores_quiet && memory_may_go {
            for alloc in self.allocs.drain(..) {
                unsafe {
                    (self.api.syn_device_free)(self.dev_id, alloc.addr, 0);
                }
            }
        } else {
            if !cores_quiet {
                // a NIC or MME core has a request unanswered and did not halt: the engine does not
                // unmap memory the core may still be reading. The allocations go with the device
                // release below, where the driver takes the whole context down.
                eprintln!(
                    "[gaudium] a NIC or MME core did not answer its last request: {} device allocations are left to the device release",
                    self.allocs.len()
                );
            } else if !drained || undrained {
                eprintln!(
                    "[gaudium] stream drain did not complete cleanly: {} device allocations and streams are left to the device release",
                    self.allocs.len()
                );
            }
            self.allocs.clear();
        }
        let mut stream_err: Option<SynapseError> = None;
        if memory_may_go {
            for s in [self.compute, self.compute2, self.h2d, self.d2h]
                .into_iter()
                .chain(self.extra.drain(..))
            {
                if !s.is_null() {
                    if let Err(e) = syn_check("synStreamDestroy", unsafe {
                        (self.api.syn_stream_destroy)(s)
                    }) {
                        stream_err.get_or_insert(e);
                    }
                }
            }
        } else {
            self.extra.clear();
        }
        let rel_res = syn_check("synDeviceRelease", unsafe {
            (self.api.syn_device_release)(self.dev_id)
        });
        let dst_res = syn_check("synDestroy", unsafe { (self.api.syn_destroy)() });
        let handoff_ok = record_teardown_outcome(
            &self.teardown_err,
            drained,
            undrained,
            cores_quiet,
            edma_active,
            stream_err.as_ref(),
            rel_res,
            dst_res,
        );
        // the runtime's teardown may leave its own signal handlers installed
        crate::signals::reassert();
        if handoff_ok {
            let _ = self.guard.transition(DevEvent::EvDevClose);
        }
    }
}

/// SynapseAI initialized without acquiring a device: graph compilation and recipe
/// (de)serialization only. Holds no card, so it can run beside a process that does.
///
/// Must outlive every `CompiledRecipe` created under it (declare it first).
pub struct CompileSession {
    api: Arc<SynapseApi>,
}

impl CompileSession {
    pub fn open(api: Arc<SynapseApi>) -> Result<Self, SynapseError> {
        // SAFETY: first Synapse lifecycle call of this process.
        syn_check("synInitialize", unsafe { (api.syn_initialize)() })?;
        // the runtime installs its own signal handlers while initializing
        crate::signals::reassert();
        Ok(Self { api })
    }
}

impl Drop for CompileSession {
    fn drop(&mut self) {
        // SAFETY: matches the `synInitialize` of `open`; no device was acquired.
        unsafe {
            (self.api.syn_destroy)();
        }
        crate::signals::reassert();
    }
}

/// Pure gate governing whether [`HpuDevice::drop`] may free HBM allocations and destroy
/// streams before closing the device: only when every stream drained cleanly, no upper layer
/// flagged undrained state, and no EDMA transfer may still be active.
pub(crate) fn should_free_device_memory(drained: bool, undrained: bool, edma_active: bool) -> bool {
    crate::verified::ikl_device_may_free(drained, undrained, edma_active)
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn record_teardown_outcome(
    teardown_err: &std::sync::Mutex<Option<String>>,
    drained: bool,
    undrained: bool,
    cores_quiet: bool,
    edma_active: bool,
    stream_err: Option<&SynapseError>,
    rel_res: Result<(), SynapseError>,
    dst_res: Result<(), SynapseError>,
) -> bool {
    let handoff_ok = crate::verified::ikl_card_handoff_ok(
        drained,
        undrained,
        cores_quiet,
        edma_active,
        stream_err.is_none() && rel_res.is_ok(),
        dst_res.is_ok(),
    );
    if !handoff_ok {
        let mut parts = Vec::new();
        if !drained || undrained {
            parts.push("streams did not drain".to_string());
        }
        if !cores_quiet {
            parts.push("NIC cores did not quiesce".to_string());
        }
        if edma_active {
            parts.push("EDMA transport remained active".to_string());
        }
        if let Some(e) = stream_err {
            parts.push(e.to_string());
        }
        if let Err(e) = &rel_res {
            parts.push(e.to_string());
        }
        if let Err(e) = &dst_res {
            parts.push(e.to_string());
        }
        let msg = format!(
            "device teardown unconfirmed ({}); refusing automatic card reuse",
            parts.join("; ")
        );
        eprintln!("[gaudium] error: {msg}");
        *teardown_err.lock().unwrap() = Some(msg);
    }
    handoff_ok
}

fn finish_partial_open_cleanup(
    streams: &[SynStreamHandle],
    mut destroy_stream: impl FnMut(SynStreamHandle) -> Result<(), SynapseError>,
    release_device: impl FnOnce() -> Result<(), SynapseError>,
    destroy_syn: impl FnOnce() -> Result<(), SynapseError>,
    teardown_err: &std::sync::Mutex<Option<String>>,
) {
    let mut stream_err: Option<SynapseError> = None;
    for &s in streams.iter().filter(|s| !s.is_null()) {
        if let Err(e) = destroy_stream(s) {
            stream_err.get_or_insert(e);
        }
    }
    let rel_res = release_device();
    let dst_res = destroy_syn();
    record_teardown_outcome(
        teardown_err,
        true,
        false,
        true,
        false,
        stream_err.as_ref(),
        rel_res,
        dst_res,
    );
    crate::signals::reassert();
}

/// Reusable Synapse-pinned host staging buffer freed automatically on drop.
///
/// Must be dropped before the owning `HpuDevice` (declare `PinnedBuf` fields before `HpuDevice`
/// in structs that hold both).
pub struct PinnedBuf {
    api: Arc<SynapseApi>,
    dev_id: SynDeviceId,
    ptr: *mut u8,
    len: usize,
    leaked: AtomicBool,
}

impl PinnedBuf {
    fn is_leaked(&self) -> bool {
        self.leaked.load(Ordering::Acquire)
    }

    /// Marks this buffer leaked on teardown via shared reference (e.g. when a synced DMA helper
    /// fails synchronization while borrowing `&PinnedBuf`) so `Drop` never calls `synHostFree`.
    pub fn mark_leaked_for_device_teardown(&self) {
        self.leaked.store(true, Ordering::Release);
    }

    /// The start of the buffer, for a copy enqueued from another thread (the buffer must outlive
    /// the copy). Returns a dangling pointer once abandoned.
    pub fn as_mut_ptr(&mut self) -> *mut u8 {
        if self.is_leaked() {
            std::ptr::NonNull::<u8>::dangling().as_ptr()
        } else {
            self.ptr
        }
    }

    pub fn len(&self) -> usize {
        if self.is_leaked() { 0 } else { self.len }
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    pub fn as_slice(&self) -> &[u8] {
        if self.is_leaked() {
            return &[];
        }
        // SAFETY: `ptr` is non-null (dangling when leaked) and valid for `len` bytes.
        unsafe { std::slice::from_raw_parts(self.ptr, self.len) }
    }

    pub fn as_mut_slice(&mut self) -> &mut [u8] {
        if self.is_leaked() {
            return &mut [];
        }
        // SAFETY: `ptr` is non-null (dangling when leaked), uniquely owned, and valid for `len` bytes.
        unsafe { std::slice::from_raw_parts_mut(self.ptr, self.len) }
    }

    /// Abandons host unmapping on drop when stream teardown could not be confirmed, preventing
    /// `synHostFree` while an unconfirmed DMA may still reference this pinned buffer while keeping
    /// zero-length slice views valid without null-pointer UB.
    pub fn leak_for_device_teardown(&mut self) {
        self.mark_leaked_for_device_teardown();
        self.ptr = std::ptr::NonNull::<u8>::dangling().as_ptr();
        self.len = 0;
    }
}

impl Drop for PinnedBuf {
    fn drop(&mut self) {
        if !*self.leaked.get_mut() && !self.ptr.is_null() {
            unsafe {
                (self.api.syn_host_free)(self.dev_id, self.ptr as *mut c_void, 0);
            }
        }
    }
}

/// Safe RAII Synapse event handle.
pub struct DeviceEvent {
    api: Arc<SynapseApi>,
    handle: SynEventHandle,
    dev_undrained: Arc<AtomicBool>,
}

impl DeviceEvent {
    /// Abandons event destruction on unconfirmed device teardown so `Drop` will not call
    /// `synEventDestroy` while an undrained stream could still reference this event.
    pub fn leak_for_device_teardown(&mut self) {
        self.handle = std::ptr::null_mut();
    }

    /// Records this event onto `dev`'s primary compute stream.
    pub fn record_compute(&self, dev: &HpuDevice) -> Result<(), SynapseError> {
        // SAFETY: `dev.compute_stream()` is a valid live stream owned by `dev`.
        syn_check("synEventRecord", unsafe {
            (self.api.syn_event_record)(self.handle, dev.compute_stream())
        })
    }

    /// Records this event onto an explicit raw stream handle.
    ///
    /// # Safety
    /// `stream` must be a valid live `SynStreamHandle` on the same device.
    pub unsafe fn record(&self, stream: SynStreamHandle) -> Result<(), SynapseError> {
        syn_check("synEventRecord", unsafe {
            (self.api.syn_event_record)(self.handle, stream)
        })
    }

    pub fn synchronize(&self) -> Result<(), SynapseError> {
        // `--busy-wait`: as in `HpuDevice::sync_stream`
        let handle = self.handle;
        let query = self.api.syn_event_query.map(|q| {
            // SAFETY: the event's own live handle, as for the blocking call below.
            move || unsafe { q(handle) }
        });
        let st = super::wait_poll::wait(
            self.dev_undrained.load(Ordering::Acquire),
            query.as_ref().map(|q| q as &dyn Fn() -> SynStatus),
            // SAFETY: the event's own live handle.
            || unsafe { (self.api.syn_event_synchronize)(handle) },
        );
        syn_check("synEventSynchronize", st)
    }

    pub fn elapsed_ns(start: &Self, end: &Self) -> Result<u64, SynapseError> {
        let mut ns = 0u64;
        syn_check("synEventElapsedTime", unsafe {
            (start.api.syn_event_elapsed_time)(&mut ns, start.handle, end.handle)
        })?;
        Ok(ns)
    }
}

impl Drop for DeviceEvent {
    fn drop(&mut self) {
        if !self.handle.is_null() && !self.dev_undrained.load(Ordering::Acquire) {
            unsafe {
                (self.api.syn_event_destroy)(self.handle);
            }
        }
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use crate::synapse::ffi::*;
    use std::cell::RefCell;
    use std::ffi::{c_char, c_int, c_uint};

    #[derive(Default)]
    pub(crate) struct MockLog {
        pub synced_streams: Vec<usize>,
        pub fail_stream_sync: Vec<(usize, SynStatus)>,
        pub fail_event_sync: Option<SynStatus>,
        pub fail_mem_copy: Option<SynStatus>,
        pub mem_copy_calls: usize,
        pub fail_mem_copy_on_call: Option<(usize, SynStatus)>,
        pub host_allocs: Vec<Vec<u8>>,
        pub device_frees: usize,
        pub stream_destroys: usize,
        pub device_releases: usize,
        pub syn_destroys: usize,
        pub host_frees: usize,
        pub host_unmaps: usize,
        pub event_destroys: usize,
        pub recipe_destroys: usize,
        pub launch_calls: usize,
        pub fail_launch_on_call: Option<(usize, SynStatus)>,
        /// The streams `synStreamQuery` was called for, in order ([`mock_api_with_query`]).
        pub queried_streams: Vec<usize>,
        pub event_queries: usize,
        pub event_syncs: usize,
        /// What the query calls return (`None`: `synSuccess`).
        pub query_status: Option<SynStatus>,
    }

    thread_local! {
        pub(crate) static MOCK: RefCell<MockLog> = RefCell::new(MockLog::default());
    }

    unsafe extern "C" fn stub_ok0() -> SynStatus {
        SYN_SUCCESS
    }
    unsafe extern "C" fn stub_syn_destroy() -> SynStatus {
        MOCK.with(|m| m.borrow_mut().syn_destroys += 1);
        SYN_SUCCESS
    }
    unsafe extern "C" fn stub_driver_ver(_: *mut c_char, _: c_int) -> SynStatus {
        SYN_SUCCESS
    }
    unsafe extern "C" fn stub_acq(_: *mut SynDeviceId, _: u32) -> SynStatus {
        SYN_SUCCESS
    }
    unsafe extern "C" fn stub_release(_: SynDeviceId) -> SynStatus {
        MOCK.with(|m| m.borrow_mut().device_releases += 1);
        SYN_SUCCESS
    }
    unsafe extern "C" fn stub_mem_info(_: SynDeviceId, _: *mut u64, _: *mut u64) -> SynStatus {
        SYN_SUCCESS
    }
    unsafe extern "C" fn stub_dmalloc(_: SynDeviceId, _: u64, _: u64, _: u32, _: *mut u64) -> SynStatus {
        SYN_SUCCESS
    }
    unsafe extern "C" fn stub_dfree(_: SynDeviceId, _: u64, _: u32) -> SynStatus {
        MOCK.with(|m| m.borrow_mut().device_frees += 1);
        SYN_SUCCESS
    }
    unsafe extern "C" fn stub_host_map(_: SynDeviceId, _: u64, _: *const c_void) -> SynStatus {
        SYN_SUCCESS
    }
    unsafe extern "C" fn stub_host_unmap(_: SynDeviceId, _: *const c_void) -> SynStatus {
        MOCK.with(|m| m.borrow_mut().host_unmaps += 1);
        SYN_SUCCESS
    }
    unsafe extern "C" fn stub_host_malloc(
        _: SynDeviceId,
        size: u64,
        _: u32,
        out: *mut *mut c_void,
    ) -> SynStatus {
        if !out.is_null() {
            let n = usize::try_from(size).unwrap_or(0).max(1);
            let mut buf = vec![0x5Au8; n];
            let ptr = buf.as_mut_ptr() as *mut c_void;
            MOCK.with(|m| m.borrow_mut().host_allocs.push(buf));
            // SAFETY: `out` is a valid caller slot and `buf` lives in `MOCK` until reset.
            unsafe {
                *out = ptr;
            }
        }
        SYN_SUCCESS
    }
    unsafe extern "C" fn stub_host_free(_: SynDeviceId, _: *const c_void, _: u32) -> SynStatus {
        MOCK.with(|m| m.borrow_mut().host_frees += 1);
        SYN_SUCCESS
    }
    unsafe extern "C" fn stub_stream_create(_: *mut SynStreamHandle, _: SynDeviceId, _: u32) -> SynStatus {
        SYN_SUCCESS
    }
    unsafe extern "C" fn stub_stream_destroy(_: SynStreamHandle) -> SynStatus {
        MOCK.with(|m| m.borrow_mut().stream_destroys += 1);
        SYN_SUCCESS
    }
    unsafe extern "C" fn stub_stream_sync(s: SynStreamHandle) -> SynStatus {
        let id = s as usize;
        MOCK.with(|m| {
            let mut st = m.borrow_mut();
            st.synced_streams.push(id);
            st.fail_stream_sync
                .iter()
                .find(|&&(target, _)| target == id)
                .map_or(SYN_SUCCESS, |&(_, code)| code)
        })
    }
    unsafe extern "C" fn stub_stream_wait(_: SynStreamHandle, _: SynEventHandle, _: u32) -> SynStatus {
        SYN_SUCCESS
    }
    unsafe extern "C" fn stub_ev_create(out: *mut SynEventHandle, _: SynDeviceId, _: u32) -> SynStatus {
        if !out.is_null() {
            // SAFETY: Valid caller output slot in tests; `stub_ev_destroy` never dereferences it.
            unsafe {
                *out = 1usize as SynEventHandle;
            }
        }
        SYN_SUCCESS
    }
    unsafe extern "C" fn stub_ev_destroy(_: SynEventHandle) -> SynStatus {
        MOCK.with(|m| m.borrow_mut().event_destroys += 1);
        SYN_SUCCESS
    }
    unsafe extern "C" fn stub_ev_record(_: SynEventHandle, _: SynStreamHandle) -> SynStatus {
        SYN_SUCCESS
    }
    unsafe extern "C" fn stub_ev_sync(_: SynEventHandle) -> SynStatus {
        MOCK.with(|m| {
            let mut st = m.borrow_mut();
            st.event_syncs += 1;
            st.fail_event_sync.unwrap_or(SYN_SUCCESS)
        })
    }
    unsafe extern "C" fn stub_stream_query(s: SynStreamHandle) -> SynStatus {
        MOCK.with(|m| {
            let mut st = m.borrow_mut();
            st.queried_streams.push(s as usize);
            st.query_status.unwrap_or(SYN_SUCCESS)
        })
    }
    unsafe extern "C" fn stub_ev_query(_: SynEventHandle) -> SynStatus {
        MOCK.with(|m| {
            let mut st = m.borrow_mut();
            st.event_queries += 1;
            st.query_status.unwrap_or(SYN_SUCCESS)
        })
    }
    unsafe extern "C" fn stub_ev_elapsed(_: *mut u64, _: SynEventHandle, _: SynEventHandle) -> SynStatus {
        SYN_SUCCESS
    }
    unsafe extern "C" fn stub_memcpy(_: SynStreamHandle, _: u64, _: u64, _: u64, _: u32) -> SynStatus {
        MOCK.with(|m| {
            let mut st = m.borrow_mut();
            st.mem_copy_calls += 1;
            let call = st.mem_copy_calls;
            if let Some((target_call, code)) = st.fail_mem_copy_on_call {
                if call == target_call {
                    return code;
                }
            }
            st.fail_mem_copy.unwrap_or(SYN_SUCCESS)
        })
    }
    unsafe extern "C" fn stub_memset(_: u64, _: u32, _: usize, _: SynStreamHandle) -> SynStatus {
        SYN_SUCCESS
    }
    unsafe extern "C" fn stub_g_create(_: *mut SynGraphHandle, _: u32) -> SynStatus {
        SYN_SUCCESS
    }
    unsafe extern "C" fn stub_g_destroy(_: SynGraphHandle) -> SynStatus {
        SYN_SUCCESS
    }
    unsafe extern "C" fn stub_g_compile(
        out: *mut SynRecipeHandle,
        _: SynGraphHandle,
        _: *const c_char,
        _: *const c_char,
    ) -> SynStatus {
        if !out.is_null() {
            // SAFETY: Valid caller output slot in tests; `stub_r_destroy` never dereferences it.
            unsafe {
                *out = 1usize as SynRecipeHandle;
            }
        }
        SYN_SUCCESS
    }
    unsafe extern "C" fn stub_g_attr(_: SynGraphHandle, _: *const u32, _: *const u64, _: u32) -> SynStatus {
        SYN_SUCCESS
    }
    unsafe extern "C" fn stub_sec_create(_: *mut SynSectionHandle, _: u64, _: SynGraphHandle) -> SynStatus {
        SYN_SUCCESS
    }
    unsafe extern "C" fn stub_sec_bool(_: SynSectionHandle, _: bool) -> SynStatus {
        SYN_SUCCESS
    }
    unsafe extern "C" fn stub_sec_destroy(_: SynSectionHandle) -> SynStatus {
        SYN_SUCCESS
    }
    unsafe extern "C" fn stub_t_create(
        _: *mut SynTensor,
        _: SynGraphHandle,
        _: u32,
        _: *const c_char,
    ) -> SynStatus {
        SYN_SUCCESS
    }
    unsafe extern "C" fn stub_t_assign(_: SynTensor, _: SynSectionHandle, _: u64) -> SynStatus {
        SYN_SUCCESS
    }
    unsafe extern "C" fn stub_t_geom(_: SynTensor, _: *const SynTensorGeometry, _: u32) -> SynStatus {
        SYN_SUCCESS
    }
    unsafe extern "C" fn stub_t_dtype(_: SynTensor, _: u32) -> SynStatus {
        SYN_SUCCESS
    }
    unsafe extern "C" fn stub_t_layout(_: SynTensor, _: *const SynTensorDeviceFullLayout) -> SynStatus {
        SYN_SUCCESS
    }
    unsafe extern "C" fn stub_t_perm(_: SynTensor, _: i8) -> SynStatus {
        SYN_SUCCESS
    }
    unsafe extern "C" fn stub_t_destroy(_: SynTensor) -> SynStatus {
        SYN_SUCCESS
    }
    unsafe extern "C" fn stub_node_create(
        _: SynGraphHandle,
        _: *const SynTensor,
        _: *const SynTensor,
        _: u32,
        _: u32,
        _: *const c_void,
        _: c_uint,
        _: *const c_char,
        _: *const c_char,
        _: *mut SynNodeId,
        _: *const *const c_char,
        _: *const *const c_char,
    ) -> SynStatus {
        SYN_SUCCESS
    }
    unsafe extern "C" fn stub_node_dep(
        _: SynGraphHandle,
        _: *const SynNodeId,
        _: *const SynNodeId,
        _: u32,
        _: u32,
    ) -> SynStatus {
        SYN_SUCCESS
    }
    unsafe extern "C" fn stub_r_path(_: SynRecipeHandle, _: *const c_char) -> SynStatus {
        SYN_SUCCESS
    }
    unsafe extern "C" fn stub_r_deser(_: *mut SynRecipeHandle, _: *const c_char) -> SynStatus {
        SYN_SUCCESS
    }
    unsafe extern "C" fn stub_r_destroy(_: SynRecipeHandle) -> SynStatus {
        MOCK.with(|m| m.borrow_mut().recipe_destroys += 1);
        SYN_SUCCESS
    }
    unsafe extern "C" fn stub_r_attr(
        _: *mut u64,
        _: *const u32,
        _: c_uint,
        _: SynRecipeHandle,
    ) -> SynStatus {
        SYN_SUCCESS
    }
    unsafe extern "C" fn stub_ws_size(_: *mut u64, _: SynRecipeHandle) -> SynStatus {
        SYN_SUCCESS
    }
    unsafe extern "C" fn stub_ret_amt(_: SynRecipeHandle, _: *mut u32) -> SynStatus {
        SYN_SUCCESS
    }
    unsafe extern "C" fn stub_ret_ids(_: SynRecipeHandle, _: *mut u64, _: u32) -> SynStatus {
        SYN_SUCCESS
    }
    unsafe extern "C" fn stub_ret_info(
        _: SynRecipeHandle,
        _: u32,
        _: *mut SynRetrievedLaunchTensorInfoExt,
    ) -> SynStatus {
        SYN_SUCCESS
    }
    unsafe extern "C" fn stub_launch(
        _: SynStreamHandle,
        _: *const SynLaunchTensorInfoExt,
        _: u32,
        _: u64,
        _: SynRecipeHandle,
        _: *mut SynEventHandle,
        _: u32,
        _: u32,
    ) -> SynStatus {
        MOCK.with(|m| {
            let mut st = m.borrow_mut();
            st.launch_calls += 1;
            if let Some((target, code)) = st.fail_launch_on_call {
                if st.launch_calls == target {
                    return code;
                }
            }
            SYN_SUCCESS
        })
    }
    unsafe extern "C" fn stub_cfg_set(_: *const c_char, _: *const c_char) -> SynStatus {
        SYN_SUCCESS
    }
    unsafe extern "C" fn stub_cfg_get(_: *const c_char, _: *mut c_char, _: u64) -> SynStatus {
        SYN_SUCCESS
    }

    /// [`mock_api`] is a runtime without the query calls (`None`, the zeroed fields); this one
    /// has them, for the `--busy-wait` tests.
    pub(crate) fn mock_api_with_query() -> Arc<SynapseApi> {
        let mut api = mock_api();
        let a = Arc::get_mut(&mut api).expect("a fresh mock");
        a.syn_stream_query = Some(stub_stream_query);
        a.syn_event_query = Some(stub_ev_query);
        api
    }

    pub(crate) fn mock_api() -> Arc<SynapseApi> {
        let mut slot = std::mem::MaybeUninit::<SynapseApi>::zeroed();
        let p = slot.as_mut_ptr();
        // SAFETY: All `pub` fields are initialized below; the sole private `handle` pointer
        // remains null, which `SynapseApi::drop` checks before calling `dlclose`.
        unsafe {
            std::ptr::addr_of_mut!((*p).syn_initialize).write(stub_ok0);
            std::ptr::addr_of_mut!((*p).syn_destroy).write(stub_syn_destroy);
            std::ptr::addr_of_mut!((*p).syn_driver_get_version).write(stub_driver_ver);
            std::ptr::addr_of_mut!((*p).syn_device_acquire_by_type).write(stub_acq);
            std::ptr::addr_of_mut!((*p).syn_device_release).write(stub_release);
            std::ptr::addr_of_mut!((*p).syn_device_get_memory_info).write(stub_mem_info);
            std::ptr::addr_of_mut!((*p).syn_device_malloc).write(stub_dmalloc);
            std::ptr::addr_of_mut!((*p).syn_device_free).write(stub_dfree);
            std::ptr::addr_of_mut!((*p).syn_host_map).write(stub_host_map);
            std::ptr::addr_of_mut!((*p).syn_host_unmap).write(stub_host_unmap);
            std::ptr::addr_of_mut!((*p).syn_host_malloc).write(stub_host_malloc);
            std::ptr::addr_of_mut!((*p).syn_host_free).write(stub_host_free);
            std::ptr::addr_of_mut!((*p).syn_stream_create_generic).write(stub_stream_create);
            std::ptr::addr_of_mut!((*p).syn_stream_destroy).write(stub_stream_destroy);
            std::ptr::addr_of_mut!((*p).syn_stream_synchronize).write(stub_stream_sync);
            std::ptr::addr_of_mut!((*p).syn_stream_wait_event).write(stub_stream_wait);
            std::ptr::addr_of_mut!((*p).syn_event_create).write(stub_ev_create);
            std::ptr::addr_of_mut!((*p).syn_event_destroy).write(stub_ev_destroy);
            std::ptr::addr_of_mut!((*p).syn_event_record).write(stub_ev_record);
            std::ptr::addr_of_mut!((*p).syn_event_synchronize).write(stub_ev_sync);
            std::ptr::addr_of_mut!((*p).syn_event_elapsed_time).write(stub_ev_elapsed);
            std::ptr::addr_of_mut!((*p).syn_mem_copy_async).write(stub_memcpy);
            std::ptr::addr_of_mut!((*p).syn_memset_d32_async).write(stub_memset);
            std::ptr::addr_of_mut!((*p).syn_graph_create).write(stub_g_create);
            std::ptr::addr_of_mut!((*p).syn_graph_destroy).write(stub_g_destroy);
            std::ptr::addr_of_mut!((*p).syn_graph_compile).write(stub_g_compile);
            std::ptr::addr_of_mut!((*p).syn_graph_set_attribute).write(stub_g_attr);
            std::ptr::addr_of_mut!((*p).syn_section_create).write(stub_sec_create);
            std::ptr::addr_of_mut!((*p).syn_section_set_persistent).write(stub_sec_bool);
            std::ptr::addr_of_mut!((*p).syn_section_set_rmw).write(stub_sec_bool);
            std::ptr::addr_of_mut!((*p).syn_section_destroy).write(stub_sec_destroy);
            std::ptr::addr_of_mut!((*p).syn_tensor_handle_create).write(stub_t_create);
            std::ptr::addr_of_mut!((*p).syn_tensor_assign_to_section).write(stub_t_assign);
            std::ptr::addr_of_mut!((*p).syn_tensor_set_geometry).write(stub_t_geom);
            std::ptr::addr_of_mut!((*p).syn_tensor_set_device_data_type).write(stub_t_dtype);
            std::ptr::addr_of_mut!((*p).syn_tensor_set_device_full_layout).write(stub_t_layout);
            std::ptr::addr_of_mut!((*p).syn_tensor_set_allow_permutation).write(stub_t_perm);
            std::ptr::addr_of_mut!((*p).syn_tensor_destroy).write(stub_t_destroy);
            std::ptr::addr_of_mut!((*p).syn_node_create_with_id).write(stub_node_create);
            std::ptr::addr_of_mut!((*p).syn_node_dependency_set).write(stub_node_dep);
            std::ptr::addr_of_mut!((*p).syn_node_set_user_programmability).write(None);
            std::ptr::addr_of_mut!((*p).syn_recipe_serialize).write(stub_r_path);
            std::ptr::addr_of_mut!((*p).syn_recipe_deserialize).write(stub_r_deser);
            std::ptr::addr_of_mut!((*p).syn_recipe_destroy).write(stub_r_destroy);
            std::ptr::addr_of_mut!((*p).syn_recipe_get_attribute).write(stub_r_attr);
            std::ptr::addr_of_mut!((*p).syn_workspace_get_size).write(stub_ws_size);
            std::ptr::addr_of_mut!((*p).syn_tensor_retrieve_launch_amount).write(stub_ret_amt);
            std::ptr::addr_of_mut!((*p).syn_tensor_retrieve_launch_ids).write(stub_ret_ids);
            std::ptr::addr_of_mut!((*p).syn_tensor_retrieve_launch_info_by_id_ext).write(stub_ret_info);
            std::ptr::addr_of_mut!((*p).syn_launch_with_external_events_ext).write(stub_launch);
            std::ptr::addr_of_mut!((*p).syn_configuration_set).write(stub_cfg_set);
            std::ptr::addr_of_mut!((*p).syn_configuration_get).write(stub_cfg_get);
            Arc::new(slot.assume_init())
        }
    }

    pub(crate) fn mock_device(api: Arc<SynapseApi>, extra_stream: usize) -> HpuDevice {
        let mut guard = DeviceGuard::new();
        guard.transition(DevEvent::EvSynInit).unwrap();
        guard.transition(DevEvent::EvDevAcquire).unwrap();
        guard.transition(DevEvent::EvStreamsCreate).unwrap();
        HpuDevice {
            live: Arc::new(crate::live_report::LiveReporter::disabled()),
            api,
            guard,
            dev_id: 0,
            compute: 1usize as SynStreamHandle,
            compute2: 2usize as SynStreamHandle,
            h2d: 3usize as SynStreamHandle,
            d2h: 4usize as SynStreamHandle,
            extra: if extra_stream == 0 {
                Vec::new()
            } else {
                vec![extra_stream as SynStreamHandle]
            },
            ledger: HbmLedgerGuard::new(),
            allocs: vec![HbmAllocRecord {
                addr: 0x1000,
                bytes: 4096,
                category: HbmCat::CatOther,
                label: "test".into(),
            }],
            shared_ws_addr: 0,
            shared_ws_size: 0,
            open: Arc::new(AtomicBool::new(true)),
            net_edma: None,
            flight: None,
            nic: None,
            mme: None,
            undrained: Arc::new(AtomicBool::new(false)),
            teardown_err: Arc::new(std::sync::Mutex::new(None)),
        }
    }

    #[test]
    fn hbm_arena_suballocates_aligned_and_checks_bounds() {
        let mut arena = HbmArena::new(0x1000_0000, 8192);
        let (a0, o0) = arena.suballoc(100, 128).unwrap();
        assert_eq!((a0, o0), (0x1000_0000, 0));
        let (a1, o1) = arena.suballoc(4096, 4096).unwrap();
        assert_eq!((a1, o1), (0x1000_1000, 4096));
        assert!(arena.suballoc(1, 128).is_err()); // 4096 + 4096 == 8192 full!
    }

    #[test]
    fn pinned_buf_leak_for_teardown_keeps_slices_sound_and_skips_free() {
        MOCK.with(|m| *m.borrow_mut() = MockLog::default());
        let api = mock_api();
        let mut backing = vec![0xABu8; 64];
        let mut pinned = PinnedBuf {
            api: Arc::clone(&api),
            dev_id: 0,
            ptr: backing.as_mut_ptr(),
            len: backing.len(),
            leaked: AtomicBool::new(false),
        };
        assert_eq!(pinned.len(), 64);
        assert_eq!(pinned.as_slice().len(), 64);
        pinned.leak_for_device_teardown();
        assert!(pinned.is_empty());
        assert_eq!(pinned.as_slice(), &[]);
        assert_eq!(pinned.as_mut_slice(), &[]);
        drop(pinned);
        assert_eq!(MOCK.with(|m| m.borrow().host_frees), 0);

        // Normal PinnedBuf frees on drop.
        let normal = PinnedBuf {
            api,
            dev_id: 0,
            ptr: backing.as_mut_ptr(),
            len: backing.len(),
            leaked: AtomicBool::new(false),
        };
        drop(normal);
        assert_eq!(MOCK.with(|m| m.borrow().host_frees), 1);
    }

    #[test]
    fn sync_all_visits_every_stream_even_after_failures() {
        MOCK.with(|m| {
            let mut st = MockLog::default();
            st.fail_stream_sync = vec![(1, 11), (3, 33)];
            *m.borrow_mut() = st;
        });
        let api = mock_api();
        let dev = mock_device(api, 5);
        let err = dev.sync_all().unwrap_err();
        assert_eq!(
            err,
            SynapseError::Status {
                op: "synStreamSynchronize",
                code: 11
            }
        );
        assert!(dev.is_undrained());
        MOCK.with(|m| {
            let mut st = m.borrow_mut();
            assert_eq!(st.synced_streams, vec![1, 2, 3, 4, 5]);
            // Clear injected failure so `Drop` takes the clean path here.
            st.fail_stream_sync.clear();
        });
        drop(dev);
    }

    /// `--busy-wait`: the blocking wait is called once per wait whatever the spin saw, and its
    /// status is the wait's, so a failed device is reported and poisoned as without the option.
    #[test]
    fn busy_wait_keeps_the_blocking_wait_and_its_errors() {
        // the budget is process-wide; a runtime without the query calls (every other test's
        // `mock_api`) never polls, so setting it here changes no other test
        crate::synapse::wait_poll::configure(2_000);

        // 1. the work has finished at the first poll: one query, then the blocking call
        MOCK.with(|m| *m.borrow_mut() = MockLog::default());
        let api = mock_api_with_query();
        let dev = mock_device(Arc::clone(&api), 0);
        unsafe { dev.sync_stream(dev.compute_stream()) }.unwrap();
        MOCK.with(|m| {
            let st = m.borrow();
            assert_eq!(st.queried_streams, vec![1]);
            assert_eq!(st.synced_streams, vec![1]);
        });

        // 2. a device that never finishes: the spin ends at the budget and the blocking call's
        // failure is the wait's, with its own operation name and code
        MOCK.with(|m| {
            let mut st = m.borrow_mut();
            *st = MockLog::default();
            st.query_status = Some(SYN_BUSY);
            st.fail_stream_sync = vec![(1, 17)];
        });
        let t0 = std::time::Instant::now();
        let err = unsafe { dev.sync_stream(dev.compute_stream()) }.unwrap_err();
        assert!(t0.elapsed() >= std::time::Duration::from_micros(2_000));
        assert_eq!(
            err,
            SynapseError::Status {
                op: "synStreamSynchronize",
                code: 17
            }
        );
        assert!(dev.is_undrained());
        MOCK.with(|m| {
            let st = m.borrow();
            assert!(st.queried_streams.len() > 1);
            assert_eq!(st.synced_streams, vec![1]);
        });

        // 3. the device is now undrained: later waits block without a poll
        MOCK.with(|m| {
            let mut st = m.borrow_mut();
            st.queried_streams.clear();
            st.synced_streams.clear();
        });
        assert!(unsafe { dev.sync_stream(dev.compute_stream()) }.is_err());
        let ev = dev.create_event(false).unwrap();
        ev.synchronize().unwrap();
        MOCK.with(|m| {
            let st = m.borrow();
            assert!(st.queried_streams.is_empty());
            assert_eq!(st.event_queries, 0);
            assert_eq!(st.synced_streams, vec![1]);
            assert_eq!(st.event_syncs, 1);
        });
        drop(ev);
        drop(dev);

        // 4. an event wait: a failing query is called once, and the blocking call's failure
        // is the wait's
        MOCK.with(|m| {
            let mut st = m.borrow_mut();
            *st = MockLog::default();
            st.query_status = Some(17);
            st.fail_event_sync = Some(SYN_FAIL);
        });
        let dev = mock_device(Arc::clone(&api), 0);
        let ev = dev.create_event(false).unwrap();
        assert_eq!(
            ev.synchronize().unwrap_err(),
            SynapseError::Status {
                op: "synEventSynchronize",
                code: SYN_FAIL
            }
        );
        MOCK.with(|m| {
            let mut st = m.borrow_mut();
            assert_eq!(st.event_queries, 1);
            assert_eq!(st.event_syncs, 1);
            st.fail_event_sync = None;
            st.query_status = None;
        });
        // a finished event: one query, one blocking call
        ev.synchronize().unwrap();
        MOCK.with(|m| {
            let st = m.borrow();
            assert_eq!(st.event_queries, 2);
            assert_eq!(st.event_syncs, 2);
        });
        drop(ev);
        drop(dev);
    }

    #[test]
    fn device_drop_skips_frees_and_stream_destroys_when_undrained_or_sync_fails() {
        // Case 1: upper layer marks undrained even though stream sync returns 0.
        MOCK.with(|m| *m.borrow_mut() = MockLog::default());
        let api = mock_api();
        let dev = mock_device(Arc::clone(&api), 0);
        dev.mark_undrained();
        drop(dev);
        MOCK.with(|m| {
            let st = m.borrow();
            assert_eq!(st.device_frees, 0);
            assert_eq!(st.stream_destroys, 0);
            assert_eq!(st.device_releases, 1);
            assert_eq!(st.syn_destroys, 1);
        });

        // Case 2: `synStreamSynchronize` fails on one stream during `drain_all()`.
        MOCK.with(|m| {
            let mut st = MockLog::default();
            st.fail_stream_sync = vec![(1, SYN_FAIL)];
            *m.borrow_mut() = st;
        });
        let dev2 = mock_device(Arc::clone(&api), 0);
        drop(dev2);
        MOCK.with(|m| {
            let st = m.borrow();
            assert_eq!(st.synced_streams, vec![1, 2, 3, 4]);
            assert_eq!(st.device_frees, 0);
            assert_eq!(st.stream_destroys, 0);
            assert_eq!(st.device_releases, 1);
            assert_eq!(st.syn_destroys, 1);
        });

        // Case 3: healthy drain frees HBM allocations and destroys all streams.
        MOCK.with(|m| *m.borrow_mut() = MockLog::default());
        let dev3 = mock_device(api, 0);
        drop(dev3);
        MOCK.with(|m| {
            let st = m.borrow();
            assert_eq!(st.synced_streams, vec![1, 2, 3, 4]);
            assert_eq!(st.device_frees, 1);
            assert_eq!(st.stream_destroys, 4);
            assert_eq!(st.device_releases, 1);
            assert_eq!(st.syn_destroys, 1);
        });
    }

    #[test]
    fn dma_helpers_preserve_staging_and_mark_undrained_on_sync_failure() {
        let api = mock_api();

        // 1a. `copy_h2d_sync`: enqueue failure frees temp stage without marking undrained.
        MOCK.with(|m| {
            let mut st = MockLog::default();
            st.fail_mem_copy = Some(SYN_FAIL);
            *m.borrow_mut() = st;
        });
        let dev1 = mock_device(Arc::clone(&api), 0);
        assert!(dev1.copy_h2d_sync(&[1, 2, 3, 4], 0x1000).is_err());
        assert!(!dev1.is_undrained());
        MOCK.with(|m| assert_eq!(m.borrow().host_frees, 1));
        drop(dev1);

        // 1b. `copy_h2d_sync`: post-enqueue sync failure preserves temp stage and marks undrained.
        MOCK.with(|m| {
            let mut st = MockLog::default();
            st.fail_stream_sync = vec![(3, SYN_FAIL)];
            *m.borrow_mut() = st;
        });
        let dev2 = mock_device(Arc::clone(&api), 0);
        assert!(dev2.copy_h2d_sync(&[1, 2, 3, 4], 0x1000).is_err());
        assert!(dev2.is_undrained());
        MOCK.with(|m| assert_eq!(m.borrow().host_frees, 0));
        drop(dev2);

        // 2a. `copy_d2h_sync`: enqueue failure frees temp stage without marking undrained.
        MOCK.with(|m| {
            let mut st = MockLog::default();
            st.fail_mem_copy = Some(SYN_FAIL);
            *m.borrow_mut() = st;
        });
        let dev3 = mock_device(Arc::clone(&api), 0);
        let mut out3 = [0x11u8; 4];
        assert!(dev3.copy_d2h_sync(0x1000, &mut out3).is_err());
        assert!(!dev3.is_undrained());
        assert_eq!(out3, [0x11u8; 4]);
        MOCK.with(|m| assert_eq!(m.borrow().host_frees, 1));
        drop(dev3);

        // 2b. `copy_d2h_sync`: post-enqueue sync failure preserves temp stage, leaves `dst` untouched,
        // and marks undrained.
        MOCK.with(|m| {
            let mut st = MockLog::default();
            st.fail_stream_sync = vec![(4, SYN_FAIL)];
            *m.borrow_mut() = st;
        });
        let dev4 = mock_device(Arc::clone(&api), 0);
        let mut out4 = [0x22u8; 4];
        assert!(dev4.copy_d2h_sync(0x1000, &mut out4).is_err());
        assert!(dev4.is_undrained());
        assert_eq!(out4, [0x22u8; 4]);
        MOCK.with(|m| assert_eq!(m.borrow().host_frees, 0));
        drop(dev4);

        // 3. `upload_h2d_chunked`: post-enqueue H2D sync failure leaks `stage` and marks undrained.
        MOCK.with(|m| {
            let mut st = MockLog::default();
            st.fail_stream_sync = vec![(3, SYN_FAIL)];
            *m.borrow_mut() = st;
        });
        let dev5 = mock_device(Arc::clone(&api), 0);
        let mut stage5 = dev5.alloc_pinned(64).unwrap();
        assert!(dev5.upload_h2d_chunked(&[7u8; 16], 0x2000, &mut stage5).is_err());
        assert!(dev5.is_undrained());
        assert!(stage5.is_empty());
        drop(stage5);
        MOCK.with(|m| assert_eq!(m.borrow().host_frees, 0));
        drop(dev5);

        // 4. `zero_hbm_chunked`: compute sync failure marks undrained.
        MOCK.with(|m| {
            let mut st = MockLog::default();
            st.fail_stream_sync = vec![(1, SYN_FAIL)];
            *m.borrow_mut() = st;
        });
        let dev6 = mock_device(Arc::clone(&api), 0);
        let zero_stage = dev6.alloc_pinned(64).unwrap();
        assert!(dev6.zero_hbm_chunked(0x3000, 16, &zero_stage).is_err());
        assert!(dev6.is_undrained());
        drop(zero_stage);
        drop(dev6);

        // 5. `copy_h2d_pinned_sync`: post-enqueue H2D sync failure leaks `src`, rejects reuse,
        // and skips `synHostFree` on drop.
        MOCK.with(|m| {
            let mut st = MockLog::default();
            st.fail_stream_sync = vec![(3, SYN_FAIL)];
            *m.borrow_mut() = st;
        });
        let dev7 = mock_device(Arc::clone(&api), 0);
        let mut buf7 = dev7.alloc_pinned(64).unwrap();
        assert!(dev7.copy_h2d_pinned_sync(&buf7, 8, 0x4000).is_err());
        assert!(dev7.is_undrained());
        assert!(buf7.is_empty());
        assert!(matches!(
            dev7.copy_h2d_pinned_sync(&buf7, 4, 0x4000),
            Err(SynapseError::InvalidArg(_))
        ));
        assert!(matches!(
            dev7.upload_h2d_chunked(&[1u8; 8], 0x4000, &mut buf7),
            Err(SynapseError::InvalidArg(_))
        ));
        assert!(dev7.upload_h2d_chunked(&[], 0x4000, &mut buf7).is_ok());
        drop(buf7);
        MOCK.with(|m| assert_eq!(m.borrow().host_frees, 0));
        drop(dev7);

        // 6a. `copy_h2d_pinned_batch_sync`: mid-batch enqueue failure with failing H2D prefix drain
        // marks undrained, leaks `src`, and skips `synHostFree` on drop.
        MOCK.with(|m| {
            let mut st = MockLog::default();
            st.fail_mem_copy_on_call = Some((2, SYN_FAIL));
            st.fail_stream_sync = vec![(3, SYN_FAIL)];
            *m.borrow_mut() = st;
        });
        let dev8 = mock_device(Arc::clone(&api), 0);
        let buf8 = dev8.alloc_pinned(64).unwrap();
        assert!(matches!(
            dev8.copy_h2d_pinned_batch_sync(&buf8, &[(0, 4, 0x5000), (8, 4, 0x5010)]),
            Err(SynapseError::Guard(_))
        ));
        assert!(dev8.is_undrained());
        assert!(buf8.is_empty());
        drop(buf8);
        MOCK.with(|m| assert_eq!(m.borrow().host_frees, 0));
        drop(dev8);

        // 6b. `copy_h2d_pinned_batch_sync`: mid-batch enqueue failure with clean H2D prefix drain
        // does NOT mark undrained and frees `src` on drop.
        MOCK.with(|m| {
            let mut st = MockLog::default();
            st.fail_mem_copy_on_call = Some((2, SYN_FAIL));
            *m.borrow_mut() = st;
        });
        let dev9 = mock_device(Arc::clone(&api), 0);
        let buf9 = dev9.alloc_pinned(64).unwrap();
        assert!(matches!(
            dev9.copy_h2d_pinned_batch_sync(&buf9, &[(0, 4, 0x5000), (8, 4, 0x5010)]),
            Err(SynapseError::Status { .. })
        ));
        assert!(!dev9.is_undrained());
        assert!(!buf9.is_empty());
        drop(buf9);
        MOCK.with(|m| assert_eq!(m.borrow().host_frees, 1));
        drop(dev9);

        // 6c. `copy_h2d_pinned_batch_sync`: final H2D sync failure marks undrained and skips
        // `synHostFree` on drop.
        MOCK.with(|m| {
            let mut st = MockLog::default();
            st.fail_stream_sync = vec![(3, SYN_FAIL)];
            *m.borrow_mut() = st;
        });
        let dev10 = mock_device(Arc::clone(&api), 0);
        let buf10 = dev10.alloc_pinned(64).unwrap();
        assert!(
            dev10
                .copy_h2d_pinned_batch_sync(&buf10, &[(0, 4, 0x5000), (8, 4, 0x5010)])
                .is_err()
        );
        assert!(dev10.is_undrained());
        assert!(buf10.is_empty());
        drop(buf10);
        MOCK.with(|m| assert_eq!(m.borrow().host_frees, 0));
        drop(dev10);

        // 7. `copy_d2h_pinned_sync`: post-enqueue D2H sync failure marks undrained, leaks `dst`,
        // rejects reuse, and skips `synHostFree` on drop.
        MOCK.with(|m| {
            let mut st = MockLog::default();
            st.fail_stream_sync = vec![(4, SYN_FAIL)];
            *m.borrow_mut() = st;
        });
        let dev11 = mock_device(Arc::clone(&api), 0);
        let mut buf11 = dev11.alloc_pinned(64).unwrap();
        assert!(dev11.copy_d2h_pinned_sync(0x6000, &mut buf11, 8).is_err());
        assert!(dev11.is_undrained());
        assert!(buf11.is_empty());
        assert!(matches!(
            dev11.copy_d2h_pinned_sync(0x6000, &mut buf11, 4),
            Err(SynapseError::InvalidArg(_))
        ));
        drop(buf11);
        MOCK.with(|m| assert_eq!(m.borrow().host_frees, 0));
        drop(dev11);

        // 8. `zero_hbm_chunked` H2D tail: compute sync succeeds, H2D tail sync fails -> undrained,
        // `zero_stage` leaked, and `synHostFree` skipped on drop.
        MOCK.with(|m| {
            let mut st = MockLog::default();
            st.fail_stream_sync = vec![(3, SYN_FAIL)];
            *m.borrow_mut() = st;
        });
        let dev12 = mock_device(Arc::clone(&api), 0);
        let zero_stage12 = dev12.alloc_pinned(64).unwrap();
        assert!(dev12.zero_hbm_chunked(0x7000, 6, &zero_stage12).is_err());
        assert!(dev12.is_undrained());
        assert!(zero_stage12.is_empty());
        drop(zero_stage12);
        MOCK.with(|m| assert_eq!(m.borrow().host_frees, 0));
        drop(dev12);

        // 9. `DeviceEvent`: healthy drop destroys event; undrained drop (including via panic
        // unwind) skips `synEventDestroy`.
        MOCK.with(|m| *m.borrow_mut() = MockLog::default());
        let dev13 = mock_device(Arc::clone(&api), 0);
        let ev13 = dev13.create_event(false).unwrap();
        drop(ev13);
        MOCK.with(|m| assert_eq!(m.borrow().event_destroys, 1));
        drop(dev13);

        MOCK.with(|m| *m.borrow_mut() = MockLog::default());
        let dev14 = mock_device(Arc::clone(&api), 0);
        let ev14 = dev14.create_event(false).unwrap();
        let res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let _ev = ev14;
            dev14.mark_undrained();
            panic!("simulated logprob unwind");
        }));
        assert!(res.is_err());
        MOCK.with(|m| assert_eq!(m.borrow().event_destroys, 0));
        drop(dev14);

        // 10. `enqueue_h2d_compute_batch`: refuses a leaked `PinnedBuf` before issuing any DMA.
        MOCK.with(|m| *m.borrow_mut() = MockLog::default());
        let dev15 = mock_device(Arc::clone(&api), 0);
        let buf15 = dev15.alloc_pinned(64).unwrap();
        buf15.mark_leaked_for_device_teardown();
        assert!(matches!(
            dev15.enqueue_h2d_compute_batch(&buf15, &[(0, 4, 0x8000)]),
            Err(SynapseError::InvalidArg(_))
        ));
        MOCK.with(|m| {
            let log = m.borrow();
            assert_eq!(log.mem_copy_calls, 0);
            assert_eq!(log.host_frees, 0);
        });
        drop(buf15);
        MOCK.with(|m| assert_eq!(m.borrow().host_frees, 0));
        drop(dev15);

        // 11a. `enqueue_h2d_compute_batch`: mid-batch failure after an earlier enqueue drains the
        // compute stream; when drain succeeds, `src` remains usable and frees normally on drop.
        MOCK.with(|m| {
            let mut st = MockLog::default();
            st.fail_mem_copy_on_call = Some((2, SYN_FAIL));
            *m.borrow_mut() = st;
        });
        let dev16 = mock_device(Arc::clone(&api), 0);
        let buf16 = dev16.alloc_pinned(64).unwrap();
        assert!(matches!(
            dev16.enqueue_h2d_compute_batch(&buf16, &[(0, 4, 0x8000), (8, 4, 0x8010)]),
            Err(SynapseError::Status { .. })
        ));
        MOCK.with(|m| assert_eq!(m.borrow().synced_streams, vec![1]));
        assert!(!dev16.is_undrained());
        assert_eq!(buf16.len(), 64);
        drop(buf16);
        MOCK.with(|m| assert_eq!(m.borrow().host_frees, 1));
        drop(dev16);

        // 11b. `enqueue_h2d_compute_batch`: mid-batch failure with failing compute drain marks
        // device undrained, leaks `src`, and skips `synHostFree` on drop.
        MOCK.with(|m| {
            let mut st = MockLog::default();
            st.fail_mem_copy_on_call = Some((2, SYN_FAIL));
            st.fail_stream_sync = vec![(1, SYN_FAIL)];
            *m.borrow_mut() = st;
        });
        let dev17 = mock_device(api, 0);
        let buf17 = dev17.alloc_pinned(64).unwrap();
        assert!(matches!(
            dev17.enqueue_h2d_compute_batch(&buf17, &[(0, 4, 0x8000), (8, 4, 0x8010)]),
            Err(SynapseError::Guard(_))
        ));
        MOCK.with(|m| assert_eq!(m.borrow().synced_streams, vec![1]));
        assert!(dev17.is_undrained());
        assert!(buf17.is_empty());
        drop(buf17);
        MOCK.with(|m| assert_eq!(m.borrow().host_frees, 0));
        drop(dev17);
    }

    #[test]
    fn device_drop_skips_free_when_undrained_or_edma_active() {
        assert!(should_free_device_memory(true, false, false));
        assert!(!should_free_device_memory(false, false, false));
        assert!(!should_free_device_memory(true, true, false));
        assert!(!should_free_device_memory(false, true, false));
        assert!(!should_free_device_memory(true, false, true));

        let slot = std::sync::Mutex::new(None);
        assert!(record_teardown_outcome(
            &slot,
            true,
            false,
            true,
            false,
            None,
            Ok(()),
            Ok(())
        ));
        assert!(slot.lock().unwrap().is_none());

        assert!(!record_teardown_outcome(
            &slot,
            true,
            false,
            true,
            false,
            None,
            Err(SynapseError::Status {
                op: "synDeviceRelease",
                code: -1,
            }),
            Ok(())
        ));
        let msg = slot.lock().unwrap().take().unwrap();
        assert!(msg.contains("synDeviceRelease"), "{msg}");

        assert!(!record_teardown_outcome(
            &slot,
            true,
            true,
            true,
            false,
            None,
            Ok(()),
            Ok(())
        ));
        let msg2 = slot.lock().unwrap().take().unwrap();
        assert!(msg2.contains("streams did not drain"), "{msg2}");

        // Partial open: destroys streams strictly BEFORE synDeviceRelease and synDestroy.
        let mut s1 = 1u8;
        let mut s2 = 2u8;
        let ops = std::cell::RefCell::new(Vec::<&'static str>::new());
        finish_partial_open_cleanup(
            &[
                &mut s1 as *mut u8 as SynStreamHandle,
                std::ptr::null_mut(),
                &mut s2 as *mut u8 as SynStreamHandle,
            ],
            |h| {
                let tag = if std::ptr::eq(h, (&mut s1) as *mut u8 as SynStreamHandle) {
                    "stream:1"
                } else {
                    "stream:2"
                };
                ops.borrow_mut().push(tag);
                Ok(())
            },
            || {
                ops.borrow_mut().push("release");
                Ok(())
            },
            || {
                ops.borrow_mut().push("destroy");
                Ok(())
            },
            &slot,
        );
        assert_eq!(*ops.borrow(), vec!["stream:1", "stream:2", "release", "destroy"]);
        assert!(slot.lock().unwrap().is_none());

        // Acquire/destroy failure before streams exist still populates teardown slot.
        ops.borrow_mut().clear();
        finish_partial_open_cleanup(
            &[],
            |_| {
                ops.borrow_mut().push("stream");
                Ok(())
            },
            || {
                ops.borrow_mut().push("release");
                Ok(())
            },
            || {
                ops.borrow_mut().push("destroy");
                Err(SynapseError::Status {
                    op: "synDestroy",
                    code: -2,
                })
            },
            &slot,
        );
        assert_eq!(*ops.borrow(), vec!["release", "destroy"]);
        let msg3 = slot.lock().unwrap().take().unwrap();
        assert!(msg3.contains("synDestroy"), "{msg3}");

        // Failing synStreamDestroy still destroys remaining streams, releases device, destroys
        // Synapse in exact order, and latches teardown failure.
        ops.borrow_mut().clear();
        finish_partial_open_cleanup(
            &[
                &mut s1 as *mut u8 as SynStreamHandle,
                &mut s2 as *mut u8 as SynStreamHandle,
            ],
            |h| {
                if std::ptr::eq(h, (&mut s1) as *mut u8 as SynStreamHandle) {
                    ops.borrow_mut().push("stream:1");
                    Err(SynapseError::Status {
                        op: "synStreamDestroy",
                        code: -4,
                    })
                } else {
                    ops.borrow_mut().push("stream:2");
                    Ok(())
                }
            },
            || {
                ops.borrow_mut().push("release");
                Ok(())
            },
            || {
                ops.borrow_mut().push("destroy");
                Ok(())
            },
            &slot,
        );
        assert_eq!(*ops.borrow(), vec!["stream:1", "stream:2", "release", "destroy"]);
        let msg4 = slot.lock().unwrap().take().unwrap();
        assert!(msg4.contains("synStreamDestroy"), "{msg4}");

        // Stream-creation abort with failed release still runs release before destroy.
        ops.borrow_mut().clear();
        finish_partial_open_cleanup(
            &[&mut s1 as *mut u8 as SynStreamHandle],
            |_| {
                ops.borrow_mut().push("stream:1");
                Ok(())
            },
            || {
                ops.borrow_mut().push("release");
                Err(SynapseError::Status {
                    op: "synDeviceRelease",
                    code: -3,
                })
            },
            || {
                ops.borrow_mut().push("destroy");
                Ok(())
            },
            &slot,
        );
        assert_eq!(*ops.borrow(), vec!["stream:1", "release", "destroy"]);
        let msg5 = slot.lock().unwrap().take().unwrap();
        assert!(msg5.contains("synDeviceRelease"), "{msg5}");

        // Live mock HpuDevice::drop records teardown failure and skips freeing allocations/streams
        // when flagged via `mark_undrained()` or when `drain_all()` sees a stream sync error.
        let api = mock_api();
        MOCK.with(|m| *m.borrow_mut() = MockLog::default());
        let dev_marked = mock_device(Arc::clone(&api), 0);
        let td_marked = dev_marked.teardown_status_handle();
        dev_marked.mark_undrained();
        drop(dev_marked);
        MOCK.with(|m| {
            let st = m.borrow();
            assert_eq!(st.device_frees, 0);
            assert_eq!(st.stream_destroys, 0);
            assert_eq!(st.device_releases, 1);
            assert_eq!(st.syn_destroys, 1);
        });
        assert!(td_marked
            .lock()
            .unwrap()
            .as_deref()
            .is_some_and(|s| s.contains("streams did not drain")));

        MOCK.with(|m| {
            let mut st = MockLog::default();
            st.fail_stream_sync = vec![(1, SYN_FAIL)];
            *m.borrow_mut() = st;
        });
        let dev_drain_fail = mock_device(api, 0);
        let td_drain_fail = dev_drain_fail.teardown_status_handle();
        drop(dev_drain_fail);
        MOCK.with(|m| {
            let st = m.borrow();
            assert_eq!(st.device_frees, 0);
            assert_eq!(st.stream_destroys, 0);
            assert_eq!(st.device_releases, 1);
            assert_eq!(st.syn_destroys, 1);
        });
        assert!(td_drain_fail
            .lock()
            .unwrap()
            .as_deref()
            .is_some_and(|s| s.contains("streams did not drain")));
    }
}
