//! The shared memory of an exchange between several cards at once, and the tags of its steps.

#[cfg(target_os = "linux")]
use super::shm_ring::{linux_ftruncate, linux_memfd_create, linux_mmap, linux_munmap};
use super::shm_ring::{payload_checksum, CacheLine, MappingKind};
use super::{CardRank, CardSpan, HopTiming, TransportKind};
use std::sync::atomic::{AtomicU32, AtomicU64, Ordering};
use std::sync::Arc;
use std::time::Duration;

// ===========================================================================
// Shared collective exchanges (`AllGather`, `Broadcast`, canonical `AllReduce`)
// across 1..=8 cards behind one model-agnostic trait ([`CardCollective`]).
// ===========================================================================

/// Maximum card count supported by [`ShmCollectiveArena`] and [`HostCollectiveGroup`] (issue #655).
pub const MAX_COLLECTIVE_RANKS: usize = 8;

/// Default collective wait timeout (~2 s) so any stalled peer stops every card cleanly.
pub const DEFAULT_COLLECTIVE_TIMEOUT: Duration = Duration::from_secs(2);

/// Sentinel layer index for non-layer exchanges (e.g. final LM-head argmax gather).
pub const EXCHANGE_LAYER_NONE: u32 = u32::MAX;

/// Numbered exchange identifier carried by every collective operation.
///
/// Every card counts exchanges monotonically (`seq >= 1`) and tags the active layer (`layer`).
/// Any timeout, tag mismatch, or peer failure aborts all participating cards cleanly and reports
/// `(card, seq, layer)`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ExchangeTag {
    pub seq: u64,
    pub layer: u32,
}

impl ExchangeTag {
    #[inline]
    pub const fn new(seq: u64, layer: u32) -> Self {
        Self { seq, layer }
    }
}

/// Single coordinator step decision broadcast to every card before a collective step.
///
/// No worker may change draft count, stopping, cancellation, context bucket, or exchange count
/// from its own clock or local data. Every card passes its received [`StepDecision`] to
/// [`CardCollective::barrier_ready`]; any mismatch across cards aborts and refuses the step
/// **before** compute or exchanges start.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct StepDecision {
    /// Strictly monotonic step sequence number (`>= 1`).
    pub step_seq: u64,
    /// Number of active rows processed in this step (`1` for `K=0`, `1 + draft_count` for verify).
    pub rows: u32,
    /// Whether drafting is enabled for this step.
    pub drafts_enabled: bool,
    /// Number of drafts in this step (`0` when `drafts_enabled == false`).
    pub draft_count: u32,
    /// Coordinated stop decision (EOS / token limit / stop sequence).
    pub stop: bool,
    /// Coordinated cancel decision (client disconnect / request abort).
    pub cancel: bool,
    /// Coordinated context-length bucket (`0` when unchanged/unused).
    pub ctx_bucket: u32,
    /// Exact fixed number of collective exchanges executed by this step (`0` on stop/cancel).
    /// Data-dependent loops containing exchanges are forbidden.
    pub expected_exchanges: u32,
}

impl StepDecision {
    /// Deterministic 64-bit digest covering every field of the step decision.
    pub fn digest(&self) -> u64 {
        let mut buf = [0u8; 32];
        buf[0..8].copy_from_slice(&self.step_seq.to_le_bytes());
        buf[8..12].copy_from_slice(&self.rows.to_le_bytes());
        let flags = u32::from(self.drafts_enabled)
            | (u32::from(self.stop) << 1)
            | (u32::from(self.cancel) << 2);
        buf[12..16].copy_from_slice(&flags.to_le_bytes());
        buf[16..20].copy_from_slice(&self.draft_count.to_le_bytes());
        buf[20..24].copy_from_slice(&self.ctx_bucket.to_le_bytes());
        buf[24..28].copy_from_slice(&self.expected_exchanges.to_le_bytes());
        buf[28..32].copy_from_slice(&0x5354_4550u32.to_le_bytes()); // "STEP"
        payload_checksum(&buf)
    }
}

/// Model-agnostic collective exchange interface for tensor-parallel and hybrid multi-card execution.
///
/// Every implementation preserves:
/// - **Pre-step agreement ([`CardCollective::barrier_ready`])**: all cards acknowledge `"ready"`
///   with an identical [`StepDecision`] digest before starting a step with exchanges.
/// - **Exact bit-equal `all_gather`**: rank `r`'s shard lands verbatim at offset `r * local_src.bytes`.
/// - **Canonical rank-order reductions**: sums always execute in fixed ascending order
///   `(((rank0 + rank1) + rank2) + ...)` in FP32 so outputs are bit-identical across every card
///   regardless of arrival order.
/// - **Alternating 2-bank ping-pong**: compatible with G2CFirm #175 device-fenced exchanges so
///   host-memory, doorbell, and custom NIC firmware backends swap cleanly behind this trait.
pub trait CardCollective: Send {
    fn kind(&self) -> TransportKind;
    fn rank(&self) -> CardRank;
    fn world_size(&self) -> usize;

    /// Pre-step `"ready"` barrier: verifies every card received the exact same [`StepDecision`]
    /// from the coordinator before launching compute or exchanges. Fails closed on disagreement.
    fn barrier_ready(&mut self, decision: &StepDecision) -> Result<(), String>;

    /// Gathers equal-sized shards `local_src` (`B` bytes per card) from all ranks `0..world_size`
    /// into `gathered_dst` (`world_size * B` bytes) in strict ascending rank order.
    fn all_gather(
        &mut self,
        local_src: CardSpan,
        gathered_dst: CardSpan,
        tag: ExchangeTag,
    ) -> Result<HopTiming, String>;

    /// Copies `buf` (`B` bytes) from `root` to every participating rank verbatim.
    fn broadcast(
        &mut self,
        root: CardRank,
        buf: CardSpan,
        tag: ExchangeTag,
    ) -> Result<HopTiming, String>;

    /// Reduces equal-sized FP32 buffers (`bytes % 4 == 0`) across all ranks in strict ascending
    /// canonical rank order `(((r0 + r1) + r2) + ...)` and writes the identical result to `dst`.
    fn all_reduce_ordered_f32(
        &mut self,
        local_src: CardSpan,
        dst: CardSpan,
        tag: ExchangeTag,
    ) -> Result<HopTiming, String>;

    /// Reduces equal-sized BF16 buffers (`bytes % 2 == 0`) by widening to FP32, accumulating in
    /// strict ascending canonical rank order `(((r0 + r1) + r2) + ...)`, rounding RNE back to
    /// BF16 once, and writing the identical result to `dst`.
    fn all_reduce_ordered_bf16(
        &mut self,
        local_src: CardSpan,
        dst: CardSpan,
        tag: ExchangeTag,
    ) -> Result<HopTiming, String>;

    /// Signals unrecoverable local error or peer loss so blocked peers wake cleanly without hanging.
    fn abort(&self);

    /// Drains any in-flight collective bank before teardown.
    fn close(&mut self) -> Result<(), String>;
}

const COLL_MAGIC: u64 = 0x4d43_4f4c_4c31_0002; // "MCOLL1\0\x02"

#[repr(C, align(64))]
pub(super) struct ShmCollectiveHeader {
    pub(super) magic: u64,
    pub(super) aborted: AtomicU32,
    pub(super) world_size: u32,
    pub(super) max_shard_bytes: u64,
    pub(super) slot_stride_bytes: u64,
    pub(super) bank_stride_bytes: u64,
    _pad: [u64; 3],
    /// `ready_seq[bank][rank]`: latest `seq >= 1` published into `(bank, rank)`.
    pub(super) ready_seq: [[AtomicU64; MAX_COLLECTIVE_RANKS]; 2],
    /// `done_seq[bank][rank]`: latest `seq >= 1` completely consumed from `bank` by `rank`.
    pub(super) done_seq: [[AtomicU64; MAX_COLLECTIVE_RANKS]; 2],
    /// `barrier_digest[bank][rank]`: [`StepDecision::digest`] published for `(bank, rank)`.
    pub(super) barrier_digest: [[AtomicU64; MAX_COLLECTIVE_RANKS]; 2],
    /// `barrier_ready_seq[bank][rank]`: latest `step_seq >= 1` marked ready at `(bank, rank)`.
    pub(super) barrier_ready_seq: [[AtomicU64; MAX_COLLECTIVE_RANKS]; 2],
    /// `barrier_done_seq[bank][rank]`: latest `step_seq >= 1` verified by `rank` on `bank`.
    pub(super) barrier_done_seq: [[AtomicU64; MAX_COLLECTIVE_RANKS]; 2],
}

#[repr(C, align(64))]
pub(super) struct ShmCollectiveSlotHeader {
    pub(super) seq: u64,
    pub(super) bytes: u64,
    pub(super) checksum: u64,
    pub(super) flags: u64,
    pub(super) layer: u32,
    _pad: [u32; 7],
}

const _: () = {
    assert!(std::mem::size_of::<ShmCollectiveSlotHeader>() == 64);
    assert!(std::mem::size_of::<ShmCollectiveHeader>() % 64 == 0);
};

/// Computes `(slot_stride, bank_stride, total_bytes)` for a 2-bank shared-memory collective arena.
// TODO(rusty-bends-overhaul): every (bank in 0..2, rank in 0..world_size) slot header and payload
// is 64-byte aligned, pairwise disjoint, and strictly inside total_bytes.
pub fn shm_collective_bytes(
    world_size: usize,
    max_shard_bytes: usize,
) -> Result<(usize, usize, usize), String> {
    if !(1..=MAX_COLLECTIVE_RANKS).contains(&world_size) {
        return Err(format!(
            "collective arena requires world_size in 1..={MAX_COLLECTIVE_RANKS}, got {world_size}"
        ));
    }
    if max_shard_bytes == 0 {
        return Err("collective arena requires max_shard_bytes > 0".into());
    }
    let payload_aligned = max_shard_bytes
        .checked_add(63)
        .map(|n| n & !63)
        .ok_or("collective payload alignment overflow")?;
    let slot_stride = 64usize
        .checked_add(payload_aligned)
        .ok_or("collective slot stride overflow")?;
    let bank_stride = slot_stride
        .checked_mul(world_size)
        .ok_or("collective bank stride overflow")?;
    let hdr_bytes = std::mem::size_of::<ShmCollectiveHeader>();
    let total = hdr_bytes
        .checked_add(bank_stride.checked_mul(2).ok_or("collective banks overflow")?)
        .ok_or("collective total bytes overflow")?;
    Ok((slot_stride, bank_stride, total))
}

/// Shared 2-bank ping-pong memory arena for [`HostCollectiveGroup`] (backed by Linux `memfd`
/// across OS processes or an aligned heap allocation for host unit tests).
pub struct ShmCollectiveArena {
    ptr: *mut u8,
    len: usize,
    kind: MappingKind,
}

// SAFETY: Every slot write/read is ordered strictly by `ready_seq`/`done_seq` Release/Acquire
// atomics and `aborted`.
unsafe impl Send for ShmCollectiveArena {}
unsafe impl Sync for ShmCollectiveArena {}

impl ShmCollectiveArena {
    pub fn new_heap(world_size: usize, max_shard_bytes: usize) -> Result<Arc<Self>, String> {
        let (slot_stride, bank_stride, total) = shm_collective_bytes(world_size, max_shard_bytes)?;
        let lines = total.div_ceil(64);
        let mut buf = vec![CacheLine([0u8; 64]); lines].into_boxed_slice();
        let ptr = buf.as_mut_ptr().cast::<u8>();
        let m = Self { ptr, len: total, kind: MappingKind::Heap(buf) };
        m.init_header(world_size as u32, max_shard_bytes as u64, slot_stride as u64, bank_stride as u64);
        Ok(Arc::new(m))
    }

    #[cfg(target_os = "linux")]
    pub fn create_memfd(
        name: &str,
        world_size: usize,
        max_shard_bytes: usize,
    ) -> Result<(Arc<Self>, std::os::fd::OwnedFd), String> {
        use std::ffi::CString;
        use std::os::fd::{AsRawFd, FromRawFd, OwnedFd};

        let (_, _, total) = shm_collective_bytes(world_size, max_shard_bytes)?;
        let cname = CString::new(name).map_err(|_| "invalid collective memfd name")?;
        // SAFETY: `memfd_create` with NUL-terminated name and flags=0.
        let raw_fd = unsafe { linux_memfd_create(cname.as_ptr(), 0) };
        if raw_fd < 0 {
            return Err(format!(
                "memfd_create({name}) failed: {}",
                std::io::Error::last_os_error()
            ));
        }
        // SAFETY: `raw_fd` is a fresh owned descriptor.
        let fd = unsafe { OwnedFd::from_raw_fd(raw_fd) };
        // SAFETY: sizes the new anonymous memfd to `total` bytes.
        if unsafe { linux_ftruncate(fd.as_raw_fd(), total as i64) } != 0 {
            return Err(format!(
                "ftruncate collective memfd({name}, {total}) failed: {}",
                std::io::Error::last_os_error()
            ));
        }
        let mapping = Self::map_fd(fd.as_raw_fd(), total, true, world_size, max_shard_bytes)?;
        Ok((mapping, fd))
    }

    #[cfg(target_os = "linux")]
    pub fn attach_memfd(
        fd: std::os::fd::RawFd,
        world_size: usize,
        max_shard_bytes: usize,
    ) -> Result<Arc<Self>, String> {
        let (slot_stride, bank_stride, total) = shm_collective_bytes(world_size, max_shard_bytes)?;
        let mapping = Self::map_fd(fd, total, false, world_size, max_shard_bytes)?;
        let hdr = mapping.header();
        if hdr.magic != COLL_MAGIC
            || hdr.world_size as usize != world_size
            || hdr.max_shard_bytes as usize != max_shard_bytes
            || hdr.slot_stride_bytes as usize != slot_stride
            || hdr.bank_stride_bytes as usize != bank_stride
        {
            return Err("attached collective memfd header mismatch".into());
        }
        Ok(mapping)
    }

    #[cfg(target_os = "linux")]
    fn map_fd(
        fd: std::os::fd::RawFd,
        total: usize,
        init: bool,
        world_size: usize,
        max_shard_bytes: usize,
    ) -> Result<Arc<Self>, String> {
        const PROT_READ: i32 = 1;
        const PROT_WRITE: i32 = 2;
        const MAP_SHARED: i32 = 1;
        const MAP_POPULATE: i32 = 0x8000;
        // SAFETY: valid shared memory fd of length `total`.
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
            return Err(format!(
                "mmap collective arena failed: {}",
                std::io::Error::last_os_error()
            ));
        }
        let m = Self { ptr: ptr.cast::<u8>(), len: total, kind: MappingKind::Mmap };
        if init {
            let (slot_stride, bank_stride, _) = shm_collective_bytes(world_size, max_shard_bytes)?;
            m.init_header(
                world_size as u32,
                max_shard_bytes as u64,
                slot_stride as u64,
                bank_stride as u64,
            );
        }
        Ok(Arc::new(m))
    }

    fn init_header(
        &self,
        world_size: u32,
        max_shard_bytes: u64,
        slot_stride_bytes: u64,
        bank_stride_bytes: u64,
    ) {
        // SAFETY: unique ownership at initialization; `self.ptr` is 64-byte aligned.
        let hdr = unsafe { &mut *(self.ptr.cast::<ShmCollectiveHeader>()) };
        hdr.magic = COLL_MAGIC;
        hdr.aborted.store(0, Ordering::Relaxed);
        hdr.world_size = world_size;
        hdr.max_shard_bytes = max_shard_bytes;
        hdr.slot_stride_bytes = slot_stride_bytes;
        hdr.bank_stride_bytes = bank_stride_bytes;
        for b in 0..2 {
            for r in 0..MAX_COLLECTIVE_RANKS {
                hdr.ready_seq[b][r].store(0, Ordering::Relaxed);
                hdr.done_seq[b][r].store(0, Ordering::Relaxed);
                hdr.barrier_digest[b][r].store(0, Ordering::Relaxed);
                hdr.barrier_ready_seq[b][r].store(0, Ordering::Relaxed);
                hdr.barrier_done_seq[b][r].store(0, Ordering::Relaxed);
            }
        }
        std::sync::atomic::fence(Ordering::SeqCst);
    }

    pub(super) fn header(&self) -> &ShmCollectiveHeader {
        // SAFETY: header occupies bytes `0..size_of::<ShmCollectiveHeader>()`.
        unsafe { &*(self.ptr.cast::<ShmCollectiveHeader>()) }
    }

    fn slot_offset(&self, bank: usize, rank: usize) -> usize {
        let hdr = self.header();
        debug_assert!(bank < 2 && rank < hdr.world_size as usize);
        std::mem::size_of::<ShmCollectiveHeader>()
            + bank * (hdr.bank_stride_bytes as usize)
            + rank * (hdr.slot_stride_bytes as usize)
    }

    pub(super) fn slot_header(&self, bank: usize, rank: usize) -> &ShmCollectiveSlotHeader {
        let off = self.slot_offset(bank, rank);
        // SAFETY: `off` is within `self.len` and 64-byte aligned.
        unsafe { &*(self.ptr.add(off).cast::<ShmCollectiveSlotHeader>()) }
    }

    #[allow(clippy::mut_from_ref)]
    pub(super) unsafe fn slot_header_mut(&self, bank: usize, rank: usize) -> &mut ShmCollectiveSlotHeader {
        let off = self.slot_offset(bank, rank);
        &mut *(self.ptr.add(off).cast::<ShmCollectiveSlotHeader>())
    }

    #[allow(clippy::mut_from_ref)]
    pub(super) unsafe fn slot_payload_mut(&self, bank: usize, rank: usize, len: usize) -> &mut [u8] {
        let off = self.slot_offset(bank, rank) + 64;
        debug_assert!(off + len <= self.len);
        std::slice::from_raw_parts_mut(self.ptr.add(off), len)
    }

    pub(super) unsafe fn slot_payload(&self, bank: usize, rank: usize, len: usize) -> &[u8] {
        let off = self.slot_offset(bank, rank) + 64;
        debug_assert!(off + len <= self.len);
        std::slice::from_raw_parts(self.ptr.add(off), len)
    }

    pub fn abort(&self) {
        self.header().aborted.store(1, Ordering::Release);
    }

    pub fn is_aborted(&self) -> bool {
        self.header().aborted.load(Ordering::Acquire) != 0
    }
}

impl Drop for ShmCollectiveArena {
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
