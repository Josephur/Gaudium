//! Stream synchronization, draining, Synapse events (`DeviceEvent`), and network-eDMA / HBM
//! copy dispatch for [`HpuDevice`].

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;

use crate::synapse::ffi::{
    syn_check, SynEventHandle, SynStatus, SynStreamHandle, SynapseApi, SynapseError,
};

use super::{HbmCopyStats, HpuDevice};

impl HpuDevice {
    /// Opens the transport on the idle network DMA engines and settles it with three trial
    /// copies from `scratch_src` to `scratch_dst` (two device ranges of at least
    /// [`crate::synapse::net_edma::TRIAL_BYTES`]`[2]` bytes plus 4 KiB that nothing else uses yet),
    /// each compared byte for byte with what was put in the source, with the bytes after the
    /// destination checked untouched. Returns the completion signals of one command. On an
    /// `Err` the device copies the ordinary way; a transport that died with a command possibly
    /// running stays with the device, so that no device memory is freed under it.
    pub fn enable_net_edma(
        &mut self,
        scratch_src: u64,
        scratch_dst: u64,
        verbose: bool,
    ) -> Result<u64, String> {
        use crate::synapse::net_edma::{NetEdma, TRIAL_BYTES};
        self.guard
            .check_dma()
            .map_err(|e| format!("device copies are not allowed now: {e:?}"))?;
        self.sync_all()
            .map_err(|e| format!("drain before the trial copies: {e}"))?;
        let fd = crate::synapse::flight_recorder::find_device_fd()
            .ok_or_else(|| "the card's device file is not open exactly once".to_string())?;
        let mut t = NetEdma::open(crate::synapse::comm_layer::is_off(), fd, verbose)?;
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
        use crate::synapse::net_edma::EdmaError;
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
        let st = crate::synapse::wait_poll::wait(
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
        let st = crate::synapse::wait_poll::wait(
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
