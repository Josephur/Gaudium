//! The ring in shared memory that carries spans from one card's process to the next.

mod async_ops;

use super::{
    AsyncTransferToken, BorderBank, BorderBankTracker, CardMemoryIo, CardRank, CardSpan,
    CardTransport, HopTiming, TransferKind, TransferTag, TransportKind,
};
use async_ops::HostAsyncState;
use std::collections::BTreeMap;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};

/// Lock-free, cache-line-aligned shared-memory slot header used by BOTH cross-process `memfd`
/// links and in-process test links.
///
/// Protocol per slot:
/// - `state == SLOT_EMPTY (0)`: owned by sender. Sender writes payload + tag fields, then stores
///   `SLOT_READY (1)` with `Release`.
/// - `state == SLOT_READY (1)`: owned by receiver. Receiver loads with `Acquire`, verifies tag &
///   `bytes`, performs H2D copy, then stores `SLOT_EMPTY (0)` with `Release`.
/// - Either side checks the channel's `aborted` atomic on every spin so a failed peer never hangs.
#[repr(C, align(64))]
pub struct ShmSlotHeader {
    pub state: AtomicU32,
    pub stage_hop: u16,
    pub kind: u16,
    pub step_seq: u64,
    pub lane_mask: u64,
    pub bytes: u64,
    /// Optional 64-bit payload checksum when `SLOT_FLAG_CHECKSUM` is set in `flags`.
    pub checksum: u64,
    pub flags: u64,
    pub _pad: [u64; 2],
}

const SLOT_EMPTY: u32 = 0;
const SLOT_READY: u32 = 1;
pub(super) const SLOT_FLAG_CHECKSUM: u64 = 1;

/// Fast deterministic 64-bit integrity checksum over a transfer payload (8-byte word stripe +
/// tail mix, detecting any single-bit flip, truncation, or reordering across card borders).
pub fn payload_checksum(bytes: &[u8]) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325 ^ (bytes.len() as u64);
    let mut chunks = bytes.chunks_exact(8);
    for c in &mut chunks {
        let w = u64::from_le_bytes(c.try_into().unwrap());
        h ^= w;
        h = h.wrapping_mul(0x9e37_79b9_7f4a_7c15).rotate_left(27);
    }
    for &b in chunks.remainder() {
        h ^= u64::from(b);
        h = h.wrapping_mul(0x1000_0000_01b3);
    }
    h ^= h >> 33;
    h = h.wrapping_mul(0xff51_afd7_ed55_8ccd);
    h ^= h >> 33;
    h
}

const _: () = {
    assert!(std::mem::size_of::<ShmSlotHeader>() == 64);
};

/// Shared header at byte 0 of one directed shared-memory ring (`memfd` or heap-backed).
#[repr(C, align(64))]
pub struct ShmRingHeader {
    pub magic: u64,
    pub aborted: AtomicU32,
    pub ring_slots: u32,
    pub slot_payload_bytes: u64,
    pub stride_bytes: u64,
    pub tx_count: AtomicU64,
    pub rx_count: AtomicU64,
    pub _pad: [u64; 2],
}

const SHM_MAGIC: u64 = 0x4e43_5348_4d31_0001; // "NCSHM1\0\x01"

const _: () = {
    assert!(std::mem::size_of::<ShmRingHeader>() == 64);
};

/// Computes the exact byte size of a directed shared-memory ring with `ring_slots` slots of
/// `slot_payload_bytes` each (64-byte aligned stride).
// TODO(rusty-bends-overhaul): every slot header and payload is 64-byte aligned and fits inside total_bytes.
pub fn shm_ring_bytes(ring_slots: usize, slot_payload_bytes: usize) -> Result<(usize, usize), String> {
    if ring_slots == 0 || slot_payload_bytes == 0 {
        return Err("shm ring requires nonzero slots and payload bytes".into());
    }
    let payload_aligned = slot_payload_bytes
        .checked_add(63)
        .map(|n| n & !63)
        .ok_or("shm slot payload size overflow")?;
    let stride = 64usize
        .checked_add(payload_aligned)
        .ok_or("shm slot stride overflow")?;
    let total = 64usize
        .checked_add(
            stride
                .checked_mul(ring_slots)
                .ok_or("shm total ring size overflow")?,
        )
        .ok_or("shm total ring size overflow")?;
    Ok((stride, total))
}

/// Backing storage for one directed shared-memory ring (either Linux `memfd` mmap across worker
/// processes, or an aligned heap `Vec` for host unit tests).
pub struct ShmRingMapping {
    ptr: *mut u8,
    len: usize,
    kind: MappingKind,
}

#[repr(C, align(64))]
#[derive(Clone, Copy)]
pub(super) struct CacheLine(pub(super) [u8; 64]);

pub(super) enum MappingKind {
    #[cfg(target_os = "linux")]
    Mmap,
    #[allow(dead_code)]
    Heap(Box<[CacheLine]>),
}

// SAFETY: Concurrent access to slots is synchronized exclusively by the atomic `ShmSlotHeader::state`
// release/acquire handshake and `ShmRingHeader::aborted`.
unsafe impl Send for ShmRingMapping {}
unsafe impl Sync for ShmRingMapping {}

impl ShmRingMapping {
    /// Allocates a 64-byte-aligned heap-backed ring initialized for in-process testing.
    pub fn new_heap(ring_slots: usize, slot_payload_bytes: usize) -> Result<Arc<Self>, String> {
        let (stride, total) = shm_ring_bytes(ring_slots, slot_payload_bytes)?;
        let lines = total.div_ceil(64);
        let mut buf = vec![CacheLine([0u8; 64]); lines].into_boxed_slice();
        let ptr = buf.as_mut_ptr().cast::<u8>();
        let m = Self { ptr, len: total, kind: MappingKind::Heap(buf) };
        m.init_header(ring_slots as u32, slot_payload_bytes as u64, stride as u64);
        Ok(Arc::new(m))
    }

    /// Creates a Linux `memfd` anonymous shared-memory file, sizes and maps it, and initializes
    /// its ring header. Returns the mapping plus the raw `OwnedFd` to inherit/pass to sibling workers.
    #[cfg(target_os = "linux")]
    pub fn create_memfd(
        name: &str,
        ring_slots: usize,
        slot_payload_bytes: usize,
    ) -> Result<(Arc<Self>, std::os::fd::OwnedFd), String> {
        use std::ffi::CString;
        use std::os::fd::{AsRawFd, FromRawFd, OwnedFd};

        let (_, total) = shm_ring_bytes(ring_slots, slot_payload_bytes)?;
        let cname = CString::new(name).map_err(|_| "invalid memfd name")?;
        // SAFETY: Linux syscall `memfd_create` with NUL-terminated name and flags=0 (inheritable when needed).
        let raw_fd = unsafe { linux_memfd_create(cname.as_ptr(), 0) };
        if raw_fd < 0 {
            return Err(format!(
                "memfd_create({name}) failed: {}",
                std::io::Error::last_os_error()
            ));
        }
        // SAFETY: `raw_fd` is a fresh owned fd from `memfd_create`.
        let fd = unsafe { OwnedFd::from_raw_fd(raw_fd) };
        // SAFETY: `ftruncate` sizes the new anonymous memfd to `total` bytes.
        let rc = unsafe { linux_ftruncate(fd.as_raw_fd(), total as i64) };
        if rc != 0 {
            return Err(format!(
                "ftruncate memfd({name}, {total}) failed: {}",
                std::io::Error::last_os_error()
            ));
        }
        let mapping = Self::map_fd(fd.as_raw_fd(), total, true, ring_slots, slot_payload_bytes)?;
        Ok((mapping, fd))
    }

    /// Maps an existing `memfd` / shm descriptor (e.g. inherited in a worker child) and validates
    /// its magic header.
    #[cfg(target_os = "linux")]
    pub fn attach_memfd(
        fd: std::os::fd::RawFd,
        ring_slots: usize,
        slot_payload_bytes: usize,
    ) -> Result<Arc<Self>, String> {
        let (stride, total) = shm_ring_bytes(ring_slots, slot_payload_bytes)?;
        let mapping = Self::map_fd(fd, total, false, ring_slots, slot_payload_bytes)?;
        let hdr = mapping.ring_header();
        if hdr.magic != SHM_MAGIC
            || hdr.ring_slots as usize != ring_slots
            || hdr.slot_payload_bytes as usize != slot_payload_bytes
            || hdr.stride_bytes as usize != stride
        {
            return Err("attached memfd ring header mismatch".into());
        }
        Ok(mapping)
    }

    #[cfg(target_os = "linux")]
    fn map_fd(
        fd: std::os::fd::RawFd,
        total: usize,
        init: bool,
        ring_slots: usize,
        slot_payload_bytes: usize,
    ) -> Result<Arc<Self>, String> {
        const PROT_READ: i32 = 1;
        const PROT_WRITE: i32 = 2;
        const MAP_SHARED: i32 = 1;
        const MAP_POPULATE: i32 = 0x8000;
        // SAFETY: `fd` is a valid shared memory fd of length `total`.
        // `MAP_POPULATE` pre-faults ring pages at open so the first token hop avoids page-fault jitter.
        let ptr = unsafe {
            linux_mmap(
                std::ptr::null_mut(),
                total,
                PROT_READ | PROT_WRITE,
                MAP_SHARED | MAP_POPULATE,
                fd,
                0,
            )
        };
        if ptr == (!0usize as *mut std::ffi::c_void) || ptr.is_null() {
            return Err(format!("mmap shm ring failed: {}", std::io::Error::last_os_error()));
        }
        let m = Self { ptr: ptr.cast::<u8>(), len: total, kind: MappingKind::Mmap };
        if init {
            let (stride, _) = shm_ring_bytes(ring_slots, slot_payload_bytes)?;
            m.init_header(ring_slots as u32, slot_payload_bytes as u64, stride as u64);
        }
        Ok(Arc::new(m))
    }

    fn init_header(&self, ring_slots: u32, slot_payload_bytes: u64, stride_bytes: u64) {
        // SAFETY: `self.ptr` is 64-byte aligned (mmap page-aligned or boxed u64 with size >= 64) and uniquely owned at init.
        let hdr = unsafe { &mut *(self.ptr.cast::<ShmRingHeader>()) };
        hdr.magic = SHM_MAGIC;
        hdr.aborted.store(0, Ordering::Relaxed);
        hdr.ring_slots = ring_slots;
        hdr.slot_payload_bytes = slot_payload_bytes;
        hdr.stride_bytes = stride_bytes;
        hdr.tx_count.store(0, Ordering::Relaxed);
        hdr.rx_count.store(0, Ordering::Relaxed);
        for slot in 0..ring_slots as usize {
            let sh = self.slot_header(slot);
            sh.state.store(SLOT_EMPTY, Ordering::Relaxed);
        }
        std::sync::atomic::fence(Ordering::SeqCst);
    }

    pub fn ring_header(&self) -> &ShmRingHeader {
        // SAFETY: header occupies bytes 0..64 of the valid mapping.
        unsafe { &*(self.ptr.cast::<ShmRingHeader>()) }
    }

    fn slot_offset(&self, slot: usize) -> usize {
        let hdr = self.ring_header();
        debug_assert!(slot < hdr.ring_slots as usize);
        64 + slot * (hdr.stride_bytes as usize)
    }

    fn slot_header(&self, slot: usize) -> &ShmSlotHeader {
        let off = self.slot_offset(slot);
        // SAFETY: `off` is within `self.len` and 64-byte aligned.
        unsafe { &*(self.ptr.add(off).cast::<ShmSlotHeader>()) }
    }

    #[allow(clippy::mut_from_ref)]
    unsafe fn slot_header_mut(&self, slot: usize) -> &mut ShmSlotHeader {
        let off = self.slot_offset(slot);
        &mut *(self.ptr.add(off).cast::<ShmSlotHeader>())
    }

    #[allow(clippy::mut_from_ref)]
    pub(super) unsafe fn slot_payload_mut(&self, slot: usize, len: usize) -> &mut [u8] {
        let off = self.slot_offset(slot) + 64;
        debug_assert!(off + len <= self.len);
        std::slice::from_raw_parts_mut(self.ptr.add(off), len)
    }

    unsafe fn slot_payload(&self, slot: usize, len: usize) -> &[u8] {
        let off = self.slot_offset(slot) + 64;
        debug_assert!(off + len <= self.len);
        std::slice::from_raw_parts(self.ptr.add(off), len)
    }

    pub fn abort(&self) {
        self.ring_header().aborted.store(1, Ordering::Release);
    }

    pub fn is_aborted(&self) -> bool {
        self.ring_header().aborted.load(Ordering::Acquire) != 0
    }
}

impl Drop for ShmRingMapping {
    fn drop(&mut self) {
        match &self.kind {
            #[cfg(target_os = "linux")]
            MappingKind::Mmap => {
                // SAFETY: `self.ptr` and `self.len` came from `linux_mmap`.
                unsafe {
                    let _ = linux_munmap(self.ptr.cast::<std::ffi::c_void>(), self.len);
                }
            }
            MappingKind::Heap(_) => {}
        }
    }
}

#[cfg(target_os = "linux")]
unsafe extern "C" {
    #[link_name = "memfd_create"]
    pub(super) fn linux_memfd_create(name: *const std::ffi::c_char, flags: u32) -> i32;
    #[link_name = "ftruncate"]
    pub(super) fn linux_ftruncate(fd: i32, length: i64) -> i32;
    #[link_name = "mmap"]
    pub(super) fn linux_mmap(
        addr: *mut std::ffi::c_void,
        length: usize,
        prot: i32,
        flags: i32,
        fd: i32,
        offset: i64,
    ) -> *mut std::ffi::c_void;
    #[link_name = "munmap"]
    pub(super) fn linux_munmap(addr: *mut std::ffi::c_void, length: usize) -> i32;
}

/// Directed link state tracked by one worker endpoint.
struct DirectedRing {
    ring: Arc<ShmRingMapping>,
    cursor: usize,
}

fn wait_slot_state(
    aborted: &AtomicBool,
    ring: &ShmRingMapping,
    slot: usize,
    want: u32,
    timeout: Duration,
    what: &str,
) -> Result<(), String> {
    let start = Instant::now();
    let mut spins = 0u32;
    loop {
        if aborted.load(Ordering::Acquire) || ring.is_aborted() {
            return Err(format!("{what}: transport aborted by peer failure or shutdown"));
        }
        if ring.slot_header(slot).state.load(Ordering::Acquire) == want {
            return Ok(());
        }
        if start.elapsed() >= timeout {
            return Err(format!("{what}: timed out after {timeout:?}"));
        }
        spins += 1;
        if spins < 2000 {
            std::hint::spin_loop();
        } else {
            std::thread::sleep(Duration::from_micros(50));
        }
    }
}

/// Host-memory staging transport (`TransportKind::HostMemory`).
///
/// Works identically across separate OS processes (via `ShmRingMapping::create_memfd`/`attach_memfd`)
/// and in-process unit tests (via `ShmRingMapping::new_heap`). Supports both synchronous
/// `send`/`recv` and asynchronous double-buffered (`border_buffers = 2`) `begin_send`/`finish_send`
/// and `begin_recv`/`finish_recv` with bounded background staging pumps and zero-alloc buffer reuse.
pub struct HostMemoryTransport<M: CardMemoryIo> {
    rank: CardRank,
    world_size: usize,
    timeout: Duration,
    verify_integrity: bool,
    io: M,
    /// Outgoing rings keyed by destination rank.
    tx: BTreeMap<CardRank, DirectedRing>,
    /// Incoming rings keyed by source rank.
    rx: BTreeMap<CardRank, DirectedRing>,
    /// Rings of their own for writing steps ([`TransferKind::ForwardResidual`]), so a step can
    /// overtake a prompt tile. Empty: both kinds share `tx` / `rx` in one order.
    step_tx: BTreeMap<CardRank, DirectedRing>,
    step_rx: BTreeMap<CardRank, DirectedRing>,
    aborted: Arc<AtomicBool>,
    async_state: HostAsyncState,
}

impl<M: CardMemoryIo> HostMemoryTransport<M> {
    pub fn new(
        rank: CardRank,
        world_size: usize,
        timeout: Duration,
        io: M,
        tx_rings: BTreeMap<CardRank, Arc<ShmRingMapping>>,
        rx_rings: BTreeMap<CardRank, Arc<ShmRingMapping>>,
    ) -> Self {
        Self {
            rank,
            world_size,
            timeout,
            verify_integrity: false,
            io,
            tx: tx_rings
                .into_iter()
                .map(|(r, ring)| (r, DirectedRing { ring, cursor: 0 }))
                .collect(),
            rx: rx_rings
                .into_iter()
                .map(|(r, ring)| (r, DirectedRing { ring, cursor: 0 }))
                .collect(),
            step_tx: BTreeMap::new(),
            step_rx: BTreeMap::new(),
            aborted: Arc::new(AtomicBool::new(false)),
            async_state: HostAsyncState::new(),
        }
    }

    pub fn tile_banks(&self) -> &BorderBankTracker {
        &self.async_state.tile_banks
    }

    pub fn step_banks(&self) -> &BorderBankTracker {
        &self.async_state.step_banks
    }

    /// Gives writing steps their own rings. Both ends of a link must do the same.
    pub fn with_step_rings(
        mut self,
        tx_rings: BTreeMap<CardRank, Arc<ShmRingMapping>>,
        rx_rings: BTreeMap<CardRank, Arc<ShmRingMapping>>,
    ) -> Self {
        let own = |rings: BTreeMap<CardRank, Arc<ShmRingMapping>>| {
            rings.into_iter().map(|(r, ring)| (r, DirectedRing { ring, cursor: 0 })).collect()
        };
        self.step_tx = own(tx_rings);
        self.step_rx = own(rx_rings);
        self
    }

    fn links(&self) -> impl Iterator<Item = &DirectedRing> {
        self.tx.values().chain(self.rx.values()).chain(self.step_tx.values()).chain(self.step_rx.values())
    }

    /// Enables or disables switchable per-transfer 64-bit integrity verification.
    pub fn with_integrity_check(mut self, enabled: bool) -> Self {
        self.verify_integrity = enabled;
        self
    }

    /// Mutable access to the underlying card memory adapter (for tests or worker integration).
    pub fn io_mut(&mut self) -> &mut M {
        &mut self.io
    }
}

impl<M: CardMemoryIo> CardTransport for HostMemoryTransport<M> {
    fn kind(&self) -> TransportKind {
        TransportKind::HostMemory
    }

    fn rank(&self) -> CardRank {
        self.rank
    }

    fn world_size(&self) -> usize {
        self.world_size
    }

    fn supports_async_borders(&self) -> bool {
        true
    }

    fn supports_tile_rx_prefetch(&self) -> bool {
        !self.step_rx.is_empty() || self.rx.is_empty()
    }

    fn select_send_way(&self, _payload_bytes: u64) -> Result<TransportKind, String> {
        Ok(TransportKind::HostMemory)
    }

    fn inflight_count(&self) -> usize {
        self.async_state.inflight_count()
    }

    fn begin_send(
        &mut self,
        dst_rank: CardRank,
        src: CardSpan,
        tag: TransferTag,
        bank: BorderBank,
    ) -> Result<AsyncTransferToken, String> {
        self.begin_send_async(dst_rank, src, tag, bank)
    }

    fn finish_send(&mut self, token: AsyncTransferToken) -> Result<HopTiming, String> {
        self.finish_send_async(token)
    }

    fn begin_recv(
        &mut self,
        src_rank: CardRank,
        dst: CardSpan,
        tag: TransferTag,
        bank: BorderBank,
    ) -> Result<AsyncTransferToken, String> {
        self.begin_recv_async(src_rank, dst, tag, bank)
    }

    fn finish_recv(&mut self, token: AsyncTransferToken) -> Result<HopTiming, String> {
        self.finish_recv_async(token)
    }

    fn poll_transfer(&mut self, token: AsyncTransferToken) -> Result<bool, String> {
        self.poll_transfer_async(token)
    }

    fn send(&mut self, dst_rank: CardRank, src: CardSpan, tag: TransferTag) -> Result<HopTiming, String> {
        let start = Instant::now();
        let steps = tag.kind == TransferKind::ForwardResidual && !self.step_tx.is_empty();
        let map = if steps { &mut self.step_tx } else { &mut self.tx };
        let link = map.get_mut(&dst_rank).ok_or_else(|| {
            format!(
                "rank {} has no host-memory TX link to rank {}",
                self.rank.0, dst_rank.0
            )
        })?;
        let hdr = link.ring.ring_header();
        let cap = hdr.slot_payload_bytes;
        if src.bytes == 0 || src.bytes > cap {
            return Err(format!(
                "rank {} -> {} send bytes {} outside slot capacity 1..={cap}",
                self.rank.0, dst_rank.0, src.bytes
            ));
        }
        let slots = hdr.ring_slots as usize;
        let slot = link.cursor % slots;

        wait_slot_state(
            &self.aborted,
            &link.ring,
            slot,
            SLOT_EMPTY,
            self.timeout,
            &format!("host send rank {} -> {} seq {}", self.rank.0, dst_rank.0, tag.step_seq),
        )?;

        let dma_start = Instant::now();
        // SAFETY: `state == SLOT_EMPTY` gives sender exclusive write access to this slot.
        unsafe {
            let payload = link.ring.slot_payload_mut(slot, src.bytes as usize);
            self.io.read_from_card(src, payload)?;
            let checksum = if self.verify_integrity {
                payload_checksum(payload)
            } else {
                0
            };
            let sh = link.ring.slot_header_mut(slot);
            sh.step_seq = tag.step_seq;
            sh.lane_mask = tag.lane_mask;
            sh.stage_hop = tag.stage_hop;
            sh.kind = tag.kind as u16;
            sh.bytes = src.bytes;
            sh.checksum = checksum;
            sh.flags = if self.verify_integrity { SLOT_FLAG_CHECKSUM } else { 0 };
        }
        let dma_us = dma_start.elapsed().as_secs_f64() * 1e6;

        link.ring.slot_header(slot).state.store(SLOT_READY, Ordering::Release);
        link.ring.ring_header().tx_count.fetch_add(1, Ordering::Relaxed);
        link.cursor = link.cursor.wrapping_add(1);

        Ok(HopTiming {
            bytes: src.bytes,
            elapsed_us: start.elapsed().as_secs_f64() * 1e6,
            dma_us,
        })
    }

    fn recv(&mut self, src_rank: CardRank, dst: CardSpan, tag: TransferTag) -> Result<HopTiming, String> {
        let start = Instant::now();
        let steps = tag.kind == TransferKind::ForwardResidual && !self.step_rx.is_empty();
        let map = if steps { &mut self.step_rx } else { &mut self.rx };
        let link = map.get_mut(&src_rank).ok_or_else(|| {
            format!(
                "rank {} has no host-memory RX link from rank {}",
                self.rank.0, src_rank.0
            )
        })?;
        let hdr = link.ring.ring_header();
        let slots = hdr.ring_slots as usize;
        let slot = link.cursor % slots;

        wait_slot_state(
            &self.aborted,
            &link.ring,
            slot,
            SLOT_READY,
            self.timeout,
            &format!("host recv rank {} <- {} seq {}", self.rank.0, src_rank.0, tag.step_seq),
        )?;

        // SAFETY: `state == SLOT_READY` (observed with Acquire) gives receiver exclusive read access.
        let (got_tag, got_bytes, want_checksum, has_checksum) = {
            let sh = link.ring.slot_header(slot);
            let kind = TransferKind::from_u16(sh.kind).ok_or_else(|| {
                link.ring.abort();
                format!("corrupt transfer kind {} on rank {}", sh.kind, self.rank.0)
            })?;
            (
                TransferTag {
                    step_seq: sh.step_seq,
                    lane_mask: sh.lane_mask,
                    stage_hop: sh.stage_hop,
                    kind,
                },
                sh.bytes,
                sh.checksum,
                (sh.flags & SLOT_FLAG_CHECKSUM) != 0,
            )
        };
        if got_tag != tag || got_bytes != dst.bytes {
            link.ring.abort();
            return Err(format!(
                "rank {} recv mismatch from rank {}: got tag={got_tag:?} bytes={got_bytes}, expected tag={tag:?} bytes={}",
                self.rank.0, src_rank.0, dst.bytes
            ));
        }

        let dma_start = Instant::now();
        // SAFETY: `got_bytes == dst.bytes <= slot_payload_bytes` and slot is owned by receiver.
        let copy_res = unsafe {
            let payload = link.ring.slot_payload(slot, got_bytes as usize);
            if self.verify_integrity || has_checksum {
                if self.verify_integrity && !has_checksum {
                    link.ring.abort();
                    return Err(format!(
                        "rank {} expected integrity checksum from rank {} seq {}, but sender omitted it",
                        self.rank.0, src_rank.0, tag.step_seq
                    ));
                }
                let got_checksum = payload_checksum(payload);
                if got_checksum != want_checksum {
                    link.ring.abort();
                    return Err(format!(
                        "rank {} integrity checksum mismatch from rank {} seq {}: got {got_checksum:#018x}, expected {want_checksum:#018x}",
                        self.rank.0, src_rank.0, tag.step_seq
                    ));
                }
            }
            self.io.write_to_card(dst, payload)
        };
        let dma_us = dma_start.elapsed().as_secs_f64() * 1e6;

        link.ring.slot_header(slot).state.store(SLOT_EMPTY, Ordering::Release);
        link.ring.ring_header().rx_count.fetch_add(1, Ordering::Relaxed);
        link.cursor = link.cursor.wrapping_add(1);
        copy_res?;

        Ok(HopTiming {
            bytes: dst.bytes,
            elapsed_us: start.elapsed().as_secs_f64() * 1e6,
            dma_us,
        })
    }

    fn ready(&self, src_rank: CardRank, tag: TransferTag) -> Result<bool, String> {
        let steps = tag.kind == TransferKind::ForwardResidual && !self.step_rx.is_empty();
        let map = if steps { &self.step_rx } else { &self.rx };
        let link = map.get(&src_rank).ok_or_else(|| {
            format!("rank {} has no host-memory RX link from rank {}", self.rank.0, src_rank.0)
        })?;
        if self.aborted.load(Ordering::Acquire) || link.ring.is_aborted() {
            return Err(format!(
                "host recv rank {} <- {} seq {}: transport aborted by peer failure or shutdown",
                self.rank.0, src_rank.0, tag.step_seq
            ));
        }
        let slot = link.cursor % link.ring.ring_header().ring_slots as usize;
        let sh = link.ring.slot_header(slot);
        // The tag as well: on a shared ring the next slot may hold the other kind of work.
        Ok(sh.state.load(Ordering::Acquire) == SLOT_READY
            && sh.step_seq == tag.step_seq
            && sh.kind == tag.kind as u16)
    }

    fn abort(&self) {
        self.aborted.store(true, Ordering::Release);
        for l in self.links() {
            l.ring.abort();
        }
    }

    fn close(&mut self) -> Result<(), String> {
        self.drain_async_on_close();

        // On a normal close, wait (bounded) for peers to consume any slots we sent so we never
        // poison an in-flight handoff with `ring.abort()`. If already aborted, return at once.
        let deadline = Instant::now() + self.timeout;
        for link in self.tx.values().chain(self.step_tx.values()) {
            while !self.aborted.load(Ordering::Acquire) && !link.ring.is_aborted() {
                let hdr = link.ring.ring_header();
                if hdr.rx_count.load(Ordering::Acquire) >= hdr.tx_count.load(Ordering::Acquire) {
                    break;
                }
                if Instant::now() >= deadline {
                    link.ring.abort();
                    return Err(format!(
                        "rank {} close timed out waiting for peer to drain TX ring",
                        self.rank.0
                    ));
                }
                std::thread::sleep(Duration::from_micros(50));
            }
        }
        self.aborted.store(true, Ordering::Release);
        Ok(())
    }
}

impl<M: CardMemoryIo> Drop for HostMemoryTransport<M> {
    fn drop(&mut self) {
        self.abort();
        self.async_state.shutdown_pumps();
    }
}
