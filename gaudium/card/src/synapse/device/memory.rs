//! HBM allocation, `AllocGuard` sealing, host memory pinning (`PinnedBuf`, `host_map_extents`),
//! and H2D / D2H / D2D / memset DMA helpers for [`HpuDevice`].

use std::ffi::c_void;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;

use crate::core::gemma4::HostPinGuard;
use crate::core::hbm::{check_hbm_fit, usable_hbm_bytes};
use crate::synapse::ffi::{
    syn_check, SynDeviceId, SynDmaDir, SynStreamHandle, SynapseApi, SynapseError, SYN_SUCCESS,
};
use crate::verified::{DevEvent, HbmCat};

use super::{HbmAllocRecord, HbmArena, HpuDevice};

impl HpuDevice {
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
    /// stall watchdog ([`crate::synapse::pin_watch`]); `what` names the region in its reports.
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
        let mut watch = crate::synapse::pin_watch::Watch::new(what);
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
}

/// Reusable Synapse-pinned host staging buffer freed automatically on drop.
///
/// Must be dropped before the owning `HpuDevice` (declare `PinnedBuf` fields before `HpuDevice`
/// in structs that hold both).
pub struct PinnedBuf {
    pub(super) api: Arc<SynapseApi>,
    pub(super) dev_id: SynDeviceId,
    pub(super) ptr: *mut u8,
    pub(super) len: usize,
    pub(super) leaked: AtomicBool,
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
