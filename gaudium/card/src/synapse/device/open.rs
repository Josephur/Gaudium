//! Device teardown (`Drop`), compile-only session (`CompileSession`), lifecycle accessors, and
//! partial-open cleanup helpers for [`HpuDevice`].

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;

use crate::core::hbm::HbmLedgerGuard;
use crate::core::lifecycle::DeviceGuard;
use crate::synapse::ffi::{syn_check, SynDeviceId, SynStreamHandle, SynapseApi, SynapseError};
use crate::decisions::DevEvent;

use super::HpuDevice;

impl HpuDevice {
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

    pub fn is_sealed(&self) -> bool {
        self.guard.check_alloc().is_err() && self.guard.check_launch().is_ok()
    }
}

impl Drop for HpuDevice {
    fn drop(&mut self) {
        // CRITICAL: Drain EVERY stream before freeing HBM or destroying streams/device!
        let drained = self.drain_all();
        // `--busy-wait`: what the waits of this process did so far
        if let Some(line) = crate::synapse::wait_poll::summary() {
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
pub fn should_free_device_memory(drained: bool, undrained: bool, edma_active: bool) -> bool {
    crate::decisions::ikl_device_may_free(drained, undrained, edma_active)
}

#[allow(clippy::too_many_arguments)]
pub fn record_teardown_outcome(
    teardown_err: &std::sync::Mutex<Option<String>>,
    drained: bool,
    undrained: bool,
    cores_quiet: bool,
    edma_active: bool,
    stream_err: Option<&SynapseError>,
    rel_res: Result<(), SynapseError>,
    dst_res: Result<(), SynapseError>,
) -> bool {
    let handoff_ok = crate::decisions::ikl_card_handoff_ok(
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

pub(super) fn finish_partial_open_cleanup(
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
