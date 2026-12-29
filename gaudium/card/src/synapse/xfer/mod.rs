//! Bulk copies between device memory and ordinary host memory, in both directions, through a
//! small ring of pinned buffers.
//!
//! The device can only reach host memory that is pinned and mapped for it, and pinning is the
//! one expensive and risky thing to do with a large host buffer: every page is taken long-term,
//! pages that were already touched may first have to be moved, and a mapping dies with the
//! device handle. So the memory a copy starts from or ends in (the host-RAM prefix cache) stays
//! ordinary memory, and only this ring is pinned: a few buffers, mapped once per device open
//! before anything touched them, one mapping per buffer.
//!
//! A copy is a list of [`Piece`]s (a device range and where its bytes live on the host). The
//! ring packs consecutive pieces into its buffers, hands each full buffer to the DMA at once
//! and moves on to the next one, so the link and the host copy threads work at the same time:
//! - device to host: the DMA fills buffers while the buffers it finished are copied out;
//! - host to device: buffers are filled from host memory while the DMA drains the ones before.
//!
//! Pieces whose device ranges touch become one DMA command, so the number of commands follows
//! the layout of the device buffers, not the layout of the host copy.
//!
//! The ring is used between requests only (the engine takes part in no launch then). A copy to
//! the host is synchronised before its bytes are read; a copy to the device is synchronised
//! before this module returns, so a launch enqueued afterwards reads the copied rows.
//!
//! Nothing is ever in flight against a ring buffer that is being unmapped: every function here
//! drains what it queued before it returns, on an error too ([`then_drained`]), and the ring
//! drains both transfer streams once more when it is dropped, whenever that is.
//!
//! How a copy is packed is the verified core's (`verified/host_cache.bend`, section 17): the
//! bytes placed next (`xf_take`), when a buffer is handed over (`xf_buf_full`), which buffer
//! follows (`xf_next_buf`), which bytes join the command before them (`xf_cmd_joins`), and
//! how one buffer's host copy is cut among the threads (`xf_part_take`, `xf_part_full`). This
//! file adds the offsets it is given to addresses and calls the DMA.

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::thread;
#[cfg(test)]
use std::time::Instant;

use crate::hostmem::{Admitted, AnonMap};
use crate::synapse::device::{DeviceEvent, HpuDevice, PinnedBuf};
use crate::synapse::ffi::{SYN_SUCCESS, SynDeviceId, SynStreamHandle, SynapseApi, SynapseError};

mod copy;
mod probe;
mod stream;

#[cfg(test)]
mod tests;

pub use probe::probe;
pub use stream::stream_copy;

#[cfg(test)]
use copy::run_jobs;
#[cfg(test)]
use probe::probe_admission;
#[cfg(test)]
use stream::STREAM_MIN_BYTES;

/// Buffers and bytes per buffer of the ring an engine keeps.
pub const RING_BUFS: usize = 4;
pub const RING_BUF_BYTES: usize = 64 * 1024 * 1024;
/// Host copy threads of an engine's ring. Measured on the Gaudi 2 host (`--probe-copy`): the
/// copy is bound by memory traffic, two threads carry what the machine gives and more only
/// take from each other (14.9 GiB/s to host with two, 10.4 with six).
pub const COPY_THREADS: usize = 2;
/// Host copy threads of an engine's ring for copies to the host. They mostly write memory that
/// nothing has touched yet, and the kernel clears each page at that moment on the thread that
/// writes it: 3.7 GiB/s with two threads on the Gaudi 2 host, 9.3 with six.
pub const SAVE_THREADS: usize = 6;
/// A copy to the host asks whether a request waits after each this many bytes per
/// [`COPY_THREADS`] threads it has copied out of the ring (and whenever a ring buffer is full).
const STOP_CHECK_BYTES: usize = 8 * 1024 * 1024;
/// Host copies below this stay on the calling thread.
const PAR_MIN_BYTES: usize = 2 * 1024 * 1024;

/// How the ring's memory is obtained.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RingKind {
    /// Anonymous memory backed by huge pages where the host has them, mapped for the device
    /// before it is touched (`synHostMap`).
    MappedHuge,
    /// The SDK's own pinned allocation (`synHostMalloc`).
    Malloc,
}

enum RingMem {
    Mapped {
        map: Option<AnonMap>,
        api: Arc<SynapseApi>,
        dev_id: SynDeviceId,
        dev_open: Arc<AtomicBool>,
        leaked: bool,
    },
    Pinned(PinnedBuf),
    /// Host memory that is mapped for no device (a ring driven by a made-up link in tests).
    #[cfg(test)]
    Plain(AnonMap),
}

impl RingMem {
    fn ptr(&self) -> *mut u8 {
        match self {
            Self::Mapped { map, .. } => map.as_ref().map_or_else(
                || std::ptr::NonNull::<u8>::dangling().as_ptr(),
                |m| m.as_ptr() as *mut u8,
            ),
            Self::Pinned(p) => p.as_slice().as_ptr() as *mut u8,
            #[cfg(test)]
            Self::Plain(map) => map.as_ptr() as *mut u8,
        }
    }

    fn leak_for_device_teardown(&mut self) {
        match self {
            Self::Pinned(p) => p.leak_for_device_teardown(),
            Self::Mapped { map, leaked, .. } => {
                *leaked = true;
                if let Some(m) = map.take() {
                    // Keep the virtual mapping live until context teardown rather than
                    // unmapping host memory while an unconfirmed DMA may still touch it.
                    std::mem::forget(m);
                }
            }
            #[cfg(test)]
            Self::Plain(_) => {}
        }
    }
}

impl Drop for RingMem {
    fn drop(&mut self) {
        if let Self::Mapped {
            map,
            api,
            dev_id,
            dev_open,
            leaked,
        } = self
        {
            // A device that is closed took its mappings with it; an undrained ring abandons
            // both `synHostUnmap` and `munmap` until the context tears down.
            if !*leaked && dev_open.load(Ordering::Acquire) {
                if let Some(m) = map.as_ref() {
                    // SAFETY: the pointer was mapped by `synHostMap` in `XferRing::new`; no
                    // transfer reads or writes it now (`XferRing::drop` confirmed both transfer
                    // streams drained before its buffers are dropped).
                    unsafe {
                        (api.syn_host_unmap)(*dev_id, m.as_ptr() as *const std::ffi::c_void);
                    }
                }
            }
        }
    }
}

/// One device range and where its bytes live on the host.
#[derive(Debug, Clone, Copy)]
pub struct Piece {
    pub dev: u64,
    pub host: *mut u8,
    pub len: usize,
}

/// Counters of one copy.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct XferStats {
    pub bytes: u64,
    /// DMA commands issued.
    pub commands: u64,
    /// Whole copy, first byte to last synchronisation.
    pub wall_s: f64,
    /// Host time copying between the ring and host memory.
    pub copy_s: f64,
    /// Host time waiting for the link.
    pub wait_s: f64,
    /// Thread time spent on checksums, summed over the threads that ran beside the transfers.
    pub sum_s: f64,
}

impl XferStats {
    /// Bytes per second of the whole copy (0 for an empty one).
    pub fn rate(&self) -> u64 {
        if self.bytes == 0 || self.wall_s <= 0.0 {
            return 0;
        }
        (self.bytes as f64 / self.wall_s) as u64
    }

    pub fn add(&mut self, o: &XferStats) {
        self.bytes += o.bytes;
        self.commands += o.commands;
        self.wall_s += o.wall_s;
        self.copy_s += o.copy_s;
        self.wait_s += o.wait_s;
    }
}

/// A host copy between a ring buffer and host memory.
#[derive(Clone, Copy)]
struct Job {
    ring: *mut u8,
    host: *mut u8,
    len: usize,
}

// SAFETY: a job names two disjoint byte ranges that stay valid for the copy; the threads of one
// copy get disjoint jobs.
unsafe impl Send for Job {}
unsafe impl Sync for Job {}

/// The pinned ring of one open device. It may be dropped before the device or after it: while
/// the device is open the ring drains the two transfer streams before its buffers are
/// unmapped, and a device that closes first drains every stream itself with the buffers still
/// mapped. (Declare it before the `HpuDevice` in a struct that holds both all the same: its
/// events and pinned allocations are the device's.)
pub struct XferRing {
    bufs: Vec<RingMem>,
    events: Vec<DeviceEvent>,
    buf_bytes: usize,
    threads: usize,
    /// The copy threads of a copy to the host.
    save_threads: usize,
    kind: RingKind,
    poisoned: bool,
    /// The device's two transfer streams, drained before the buffers are unmapped (`None`: a
    /// ring no device reads).
    drain: Option<RingDrain>,
}

struct RingDrain {
    api: Arc<SynapseApi>,
    d2h: SynStreamHandle,
    h2d: SynStreamHandle,
    dev_open: Arc<AtomicBool>,
    dev_undrained: Arc<AtomicBool>,
}

// SAFETY: the ring owns its buffers and events; they are used by one thread at a time.
unsafe impl Send for XferRing {}

impl XferRing {
    pub(super) fn is_poisoned(&self, dev: &HpuDevice) -> bool {
        crate::core::qwen4::drain_poison_next(self.poisoned, !dev.is_undrained())
    }

    pub fn preserve_for_teardown(&mut self) {
        self.poisoned = crate::core::qwen4::drain_poison_next(self.poisoned, false);
        if let Some(d) = self.drain.as_ref() {
            d.dev_undrained.store(true, Ordering::Release);
        }
        for b in &mut self.bufs {
            b.leak_for_device_teardown();
        }
        for ev in &mut self.events {
            ev.leak_for_device_teardown();
        }
    }
}

impl Drop for XferRing {
    fn drop(&mut self) {
        // Runs before the buffers (fields) are dropped and unmapped. Every copy drains what it
        // queued before it returns; this is for the path that did not.
        if self.poisoned {
            return;
        }
        if let Some(d) = self.drain.as_ref() {
            if d.dev_open.load(Ordering::Acquire) {
                let mut all_ok = true;
                for stream in [d.d2h, d.h2d] {
                    // SAFETY: the device is open, so its streams are live.
                    let st = unsafe { (d.api.syn_stream_synchronize)(stream) };
                    if st != SYN_SUCCESS {
                        all_ok = false;
                    }
                }
                if crate::core::qwen4::drain_poison_next(
                    d.dev_undrained.load(Ordering::Acquire),
                    all_ok,
                ) {
                    self.preserve_for_teardown();
                }
            }
        }
    }
}

/// What the ring asks of a device: the two directions of the DMA, a mark behind what was
/// queued for one ring buffer, and the two ways to wait. The engine's ring talks to the card
/// ([`DevLink`]); host tests drive the same copy loops with a link made of host memory.
pub trait Link {
    /// Queues a copy of device memory into a ring buffer.
    ///
    /// # Safety
    /// `host` must be valid for writes of `bytes` until the copy has been waited for.
    unsafe fn enqueue_d2h(
        &self,
        dev_addr: u64,
        bytes: u64,
        host: *mut u8,
    ) -> Result<(), SynapseError>;
    /// Queues a copy of a ring buffer into device memory.
    ///
    /// # Safety
    /// `host` must be valid for reads of `bytes` until the copy has been waited for.
    unsafe fn enqueue_h2d(
        &self,
        host: *const u8,
        bytes: u64,
        dev_addr: u64,
    ) -> Result<(), SynapseError>;
    /// Marks the end of what was queued for ring buffer `buf` in that direction.
    fn mark(&self, buf: usize, to_host: bool) -> Result<(), SynapseError>;
    /// Waits for everything queued before the mark of ring buffer `buf`.
    fn wait(&self, buf: usize) -> Result<(), SynapseError>;
    /// Waits for everything queued in that direction.
    fn drain(&self, to_host: bool) -> Result<(), SynapseError>;
}

/// The card as a [`Link`]: its two transfer streams and the ring's events on them.
struct DevLink<'a> {
    dev: &'a HpuDevice,
    events: &'a [DeviceEvent],
}

impl DevLink<'_> {
    fn stream(&self, to_host: bool) -> SynStreamHandle {
        if to_host {
            self.dev.d2h_stream()
        } else {
            self.dev.h2d_stream()
        }
    }
}

impl Link for DevLink<'_> {
    unsafe fn enqueue_d2h(
        &self,
        dev_addr: u64,
        bytes: u64,
        host: *mut u8,
    ) -> Result<(), SynapseError> {
        // SAFETY: the caller's contract; the ring buffer is mapped for `dev`.
        unsafe { self.dev.enqueue_d2h_raw(dev_addr, bytes, host) }
    }

    unsafe fn enqueue_h2d(
        &self,
        host: *const u8,
        bytes: u64,
        dev_addr: u64,
    ) -> Result<(), SynapseError> {
        // SAFETY: the caller's contract; the ring buffer is mapped for `dev`.
        unsafe { self.dev.enqueue_h2d_raw(host, bytes, dev_addr) }
    }

    fn mark(&self, buf: usize, to_host: bool) -> Result<(), SynapseError> {
        // SAFETY: the stream belongs to `dev`.
        unsafe { self.events[buf].record(self.stream(to_host)) }
    }

    fn wait(&self, buf: usize) -> Result<(), SynapseError> {
        self.events[buf].synchronize()
    }

    fn drain(&self, to_host: bool) -> Result<(), SynapseError> {
        // SAFETY: the stream belongs to `dev`.
        let res = unsafe { self.dev.sync_stream(self.stream(to_host)) };
        if res.is_err() {
            self.dev.mark_undrained();
        }
        res
    }
}

/// Runs `enqueue`, then `sync` whatever `enqueue` returned, and gives back the first error. A
/// command that was queued before a later one failed is complete on the device, or has failed,
/// before the caller sees the error and lets go of the host memory it names.
fn then_drained<T, E>(
    enqueue: impl FnOnce() -> Result<T, E>,
    sync: impl FnOnce() -> Result<(), E>,
) -> Result<T, E> {
    let queued = enqueue();
    let synced = sync();
    let value = queued?;
    synced.map(|()| value)
}

impl XferRing {
    /// Allocates and maps the ring: `bufs` buffers of `buf_bytes`, each its own mapping, none
    /// touched before it is pinned. Every buffer, of either kind, is taken out of `leave`
    /// ([`Self::planned_bytes`] of host memory, asked for by the caller just before): pinning
    /// makes the pages at once, so a ring the host cannot hold must be refused before it.
    pub fn new(
        dev: &HpuDevice,
        bufs: usize,
        buf_bytes: usize,
        kind: RingKind,
        threads: usize,
        mut leave: Admitted,
    ) -> Result<Self, SynapseError> {
        let bufs = bufs.max(2);
        let buf_bytes = AnonMap::mapped_len(buf_bytes as u64) as usize;
        let mut ring = Vec::with_capacity(bufs);
        let mut events = Vec::with_capacity(bufs);
        for _ in 0..bufs {
            let mem = match kind {
                RingKind::Malloc => {
                    leave.draw(buf_bytes as u64).map_err(SynapseError::Guard)?;
                    RingMem::Pinned(dev.alloc_pinned(buf_bytes)?)
                }
                RingKind::MappedHuge => {
                    let map =
                        AnonMap::new(buf_bytes as u64, &mut leave).map_err(SynapseError::Guard)?;
                    // SAFETY: `map` is live host memory of exactly this length and stays live
                    // until the unmap in `RingMem::drop`.
                    unsafe {
                        dev.host_map_extents(map.as_ptr(), &[map.len() as u64], "a transfer buffer")?
                    };
                    RingMem::Mapped {
                        map: Some(map),
                        api: Arc::clone(dev.api()),
                        dev_id: dev.device_id(),
                        dev_open: dev.open_flag(),
                        leaked: false,
                    }
                }
            };
            ring.push(mem);
            events.push(dev.create_event(false)?);
        }
        Ok(Self {
            bufs: ring,
            events,
            buf_bytes,
            threads: threads.clamp(1, 16),
            save_threads: threads.clamp(1, 16),
            kind,
            poisoned: false,
            drain: Some(RingDrain {
                api: Arc::clone(dev.api()),
                d2h: dev.d2h_stream(),
                h2d: dev.h2d_stream(),
                dev_open: dev.open_flag(),
                dev_undrained: dev.undrained_flag(),
            }),
        })
    }

    /// A ring of plain host memory that no device reads, for a made-up [`Link`].
    #[cfg(test)]
    #[cfg(test)]
    pub(super) fn on_host_memory(bufs: usize, buf_bytes: usize, threads: usize) -> Self {
        let buf_bytes = AnonMap::mapped_len(buf_bytes as u64) as usize;
        let mut leave = Admitted::ask(Self::planned_bytes(bufs, buf_bytes), u64::MAX).unwrap();
        Self {
            bufs: (0..bufs.max(2))
                .map(|_| RingMem::Plain(AnonMap::new(buf_bytes as u64, &mut leave).unwrap()))
                .collect(),
            events: Vec::new(),
            buf_bytes,
            threads: threads.clamp(1, 16),
            save_threads: threads.clamp(1, 16),
            kind: RingKind::MappedHuge,
            poisoned: false,
            drain: None,
        }
    }

    /// Host copy threads for a machine with the given parallelism: the copy is bound by memory
    /// traffic, a few threads carry it.
    pub fn default_threads() -> usize {
        thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(4)
            .clamp(1, 6)
    }

    /// Pinned host bytes of the ring.
    pub fn pinned_bytes(&self) -> u64 {
        (self.bufs.len() * self.buf_bytes) as u64
    }

    /// Pinned host bytes of a ring of `bufs` buffers of `buf_bytes`.
    pub fn planned_bytes(bufs: usize, buf_bytes: usize) -> u64 {
        bufs.max(2) as u64 * AnonMap::mapped_len(buf_bytes as u64)
    }

    pub fn kind(&self) -> RingKind {
        self.kind
    }

    pub fn threads(&self) -> usize {
        self.threads
    }

    /// Sets the copy threads of both directions.
    pub fn set_threads(&mut self, threads: usize) {
        self.threads = threads.clamp(1, 16);
        self.save_threads = self.threads;
    }

    /// Sets the copy threads of copies to the host: `threads`, and no more than half of what
    /// this machine runs at once (but never fewer than the other direction has).
    pub fn with_save_threads(mut self, threads: usize) -> Self {
        let half = thread::available_parallelism().map_or(1, |n| n.get() / 2);
        self.save_threads = threads.min(half).clamp(self.threads, 16);
        self
    }
}
