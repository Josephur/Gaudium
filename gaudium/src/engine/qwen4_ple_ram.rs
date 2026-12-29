//! Chunked background host-RAM table, 128-bit integrity checksums, checkpoint sharing,
//! persistent parallel disk I/O pool, and lookup telemetry for Qwen4 PLE tables.

use std::collections::HashMap;
use std::fs::File;
use std::os::unix::fs::FileExt;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex, OnceLock, RwLock, Weak};
use crate::threads::{self, JoinHandle};
use std::thread;
use std::time::{Duration, Instant};

use crate::core::qwen4::resolve_q4_ple_shard;
use crate::engine::qwen4::ple_storage;
use crate::engine::qwen4_ple::{
    advise, read_row_bf16_at, FileAdvice, RowDtype, ShardRef,
};
use crate::engine::host_table::{Kept, Notes, Seen};
use crate::hostmem::{Admitted, AnonMap, HostMemory};
use crate::shared_mem::SharedMap;

/// Default chunk granularity (64 MiB): ~611 chunks for the 38.15 GiB Qwen4-35B table
/// (well below Linux `vm.max_map_count`, and dropping one bad chunk loses only ~0.16% of RAM).
pub(crate) const DEFAULT_CHUNK_BYTES: u64 = 64 << 20;

/// Read slice size inside a chunk so the loader stays responsive to shutdown and live decode.
const READ_SLICE_BYTES: usize = 4 << 20;

/// Interval between background checksum scrubs of loaded chunks once loading completes.
const SCRUB_INTERVAL: Duration = Duration::from_millis(250);

/// Parallel worker threads used for background chunk loading when the engine is idle.
/// Drops to 0 while a live request is missing on disk, and 1 paced thread while replies hit RAM.
const LOADER_THREADS: usize = 4;

/// Default concurrent disk readers for uncached PLE misses (15 background threads + caller = 16).
const DEFAULT_IO_THREADS: usize = 15;

// ---------------------------------------------------------------------------
// Fast 128-bit streaming checksum (4-lane unrolled mix, >10 GB/s per core)
// ---------------------------------------------------------------------------

const K0: u64 = 0x9E37_79B9_7F4A_7C15;
const K1: u64 = 0xBF58_476D_1CE4_E5B9;
const K2: u64 = 0x94D0_49BB_1331_11EB;
const K3: u64 = 0xC2B2_AE3D_27D4_EB4F;

#[inline]
fn mix64(mut x: u64) -> u64 {
    x ^= x >> 30;
    x = x.wrapping_mul(K1);
    x ^= x >> 27;
    x = x.wrapping_mul(K2);
    x ^ (x >> 31)
}

/// Streaming 128-bit integrity hasher for RAM chunks.
pub(crate) struct ChunkHasher {
    s: [u64; 4],
    total: u64,
    tail: [u8; 32],
    tail_len: usize,
}

impl ChunkHasher {
    pub(crate) fn new() -> Self {
        Self {
            s: [K0, K1, K2, K3],
            total: 0,
            tail: [0; 32],
            tail_len: 0,
        }
    }

    #[inline]
    fn absorb_block(&mut self, block: &[u8; 32]) {
        let w0 = u64::from_le_bytes(block[0..8].try_into().unwrap());
        let w1 = u64::from_le_bytes(block[8..16].try_into().unwrap());
        let w2 = u64::from_le_bytes(block[16..24].try_into().unwrap());
        let w3 = u64::from_le_bytes(block[24..32].try_into().unwrap());
        self.s[0] = self.s[0].wrapping_add(w0.wrapping_mul(K1)).rotate_left(27).wrapping_mul(K0);
        self.s[1] = self.s[1].wrapping_add(w1.wrapping_mul(K2)).rotate_left(31).wrapping_mul(K1);
        self.s[2] = self.s[2].wrapping_add(w2.wrapping_mul(K3)).rotate_left(29).wrapping_mul(K2);
        self.s[3] = self.s[3].wrapping_add(w3.wrapping_mul(K0)).rotate_left(33).wrapping_mul(K3);
    }

    pub(crate) fn update(&mut self, mut data: &[u8]) {
        self.total = self.total.wrapping_add(data.len() as u64);
        if self.tail_len > 0 {
            let need = 32 - self.tail_len;
            let take = need.min(data.len());
            self.tail[self.tail_len..self.tail_len + take].copy_from_slice(&data[..take]);
            self.tail_len += take;
            data = &data[take..];
            if self.tail_len == 32 {
                let block = self.tail;
                self.absorb_block(&block);
                self.tail_len = 0;
            }
        }
        let (blocks, rest) = data.as_chunks::<32>();
        for block in blocks {
            self.absorb_block(block);
        }
        if !rest.is_empty() {
            self.tail[..rest.len()].copy_from_slice(rest);
            self.tail_len = rest.len();
        }
    }

    pub(crate) fn finish(mut self) -> [u64; 2] {
        if self.tail_len > 0 {
            self.tail[self.tail_len..].fill(0);
            let block = self.tail;
            self.absorb_block(&block);
        }
        let a = mix64(self.s[0] ^ self.s[2].rotate_left(19) ^ self.total);
        let b = mix64(self.s[1] ^ self.s[3].rotate_left(41) ^ self.total.wrapping_mul(K0));
        [mix64(a ^ b.rotate_left(13)), mix64(b ^ a.rotate_left(37))]
    }
}

pub(crate) fn chunk_checksum(data: &[u8]) -> [u64; 2] {
    let mut h = ChunkHasher::new();
    h.update(data);
    h.finish()
}

// ---------------------------------------------------------------------------
// Telemetry & activity tracking
// ---------------------------------------------------------------------------

/// Point-in-time counters for PLE lookups and RAM residency.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct PleLookupStats {
    pub ram_rows: u64,
    pub disk_rows: u64,
    pub disk_wait_ns: u64,
    pub loaded_chunks: u64,
    pub total_chunks: u64,
    pub loaded_bytes: u64,
    pub total_bytes: u64,
    pub corrupt_chunks: u64,
}

impl PleLookupStats {
    /// Per-request delta between `self` (after) and `before`.
    pub fn delta_since(self, before: Self) -> Self {
        Self {
            ram_rows: self.ram_rows.saturating_sub(before.ram_rows),
            disk_rows: self.disk_rows.saturating_sub(before.disk_rows),
            disk_wait_ns: self.disk_wait_ns.saturating_sub(before.disk_wait_ns),
            loaded_chunks: self.loaded_chunks,
            total_chunks: self.total_chunks,
            loaded_bytes: self.loaded_bytes,
            total_bytes: self.total_bytes,
            corrupt_chunks: self.corrupt_chunks.saturating_sub(before.corrupt_chunks),
        }
    }

    pub fn disk_wait_ms(self) -> f64 {
        self.disk_wait_ns as f64 / 1e6
    }
}

pub(crate) struct PleActivity {
    origin: Instant,
    last_lookup_ms: AtomicU64,
    last_disk_miss_ms: AtomicU64,
    in_flight_misses: AtomicUsize,
    pub(crate) ram_rows: AtomicU64,
    pub(crate) disk_rows: AtomicU64,
    pub(crate) disk_wait_ns: AtomicU64,
    /// The notes of all cards that read the server's one table.
    group: OnceLock<Group>,
}

/// The end of a shared table a process has.
enum Group {
    /// It fills the table.
    Keeper(Arc<Kept>),
    Reader(Arc<Seen>),
}

impl Group {
    fn notes(&self) -> &Notes {
        match self {
            Self::Keeper(k) => &k.notes,
            Self::Reader(s) => &s.notes,
        }
    }
}

pub(crate) struct DiskMissGuard<'a>(&'a PleActivity);

impl Drop for DiskMissGuard<'_> {
    fn drop(&mut self) {
        self.0.in_flight_misses.fetch_sub(1, Ordering::AcqRel);
    }
}

impl PleActivity {
    pub(crate) fn new() -> Self {
        Self {
            origin: Instant::now(),
            last_lookup_ms: AtomicU64::new(0),
            last_disk_miss_ms: AtomicU64::new(0),
            in_flight_misses: AtomicUsize::new(0),
            ram_rows: AtomicU64::new(0),
            disk_rows: AtomicU64::new(0),
            disk_wait_ns: AtomicU64::new(0),
            group: OnceLock::new(),
        }
    }

    #[inline]
    fn now_ms(&self) -> u64 {
        // Offset by 1 so 0 unambiguously means "never".
        (self.origin.elapsed().as_millis() as u64).saturating_add(1)
    }

    pub(crate) fn note_lookup(&self) {
        self.last_lookup_ms.store(self.now_ms(), Ordering::Relaxed);
        if let Some(g) = self.group.get() {
            g.notes().lookup();
        }
    }

    pub(crate) fn begin_disk_miss(&self) -> DiskMissGuard<'_> {
        let now = self.now_ms();
        self.last_lookup_ms.store(now, Ordering::Relaxed);
        self.last_disk_miss_ms.store(now, Ordering::Relaxed);
        self.in_flight_misses.fetch_add(1, Ordering::AcqRel);
        if let Some(g) = self.group.get() {
            g.notes().lookup();
            g.notes().miss();
        }
        DiskMissGuard(self)
    }

    fn has_in_flight_miss(&self) -> bool {
        self.in_flight_misses.load(Ordering::Acquire) > 0
    }

    fn recent_disk_miss(&self, window_ms: u64) -> bool {
        let last = self.last_disk_miss_ms.load(Ordering::Relaxed);
        last != 0 && self.now_ms().saturating_sub(last) <= window_ms || self.group.get().is_some_and(|g| g.notes().missed(window_ms))
    }

    fn recent_lookup(&self, window_ms: u64) -> bool {
        let last = self.last_lookup_ms.load(Ordering::Relaxed);
        last != 0 && self.now_ms().saturating_sub(last) <= window_ms || self.group.get().is_some_and(|g| g.notes().looked_up(window_ms))
    }
}

// ---------------------------------------------------------------------------
// Checkpoint sharing key & registry
// ---------------------------------------------------------------------------

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub(crate) struct TableKey {
    pub(crate) dir: PathBuf,
    pub(crate) prefix: String,
    pub(crate) ple_layer_index: u64,
    pub(crate) total_rows: u64,
    pub(crate) row_width: usize,
    /// The one the server keeps for several cards.
    pub(crate) group: bool,
}

static SHARED_TABLES: OnceLock<Mutex<HashMap<TableKey, Weak<ResidentTable>>>> = OnceLock::new();

fn registry() -> &'static Mutex<HashMap<TableKey, Weak<ResidentTable>>> {
    SHARED_TABLES.get_or_init(|| Mutex::new(HashMap::new()))
}

// ---------------------------------------------------------------------------
// Chunked resident table + background loader + checksum scrubber
// ---------------------------------------------------------------------------

/// The memory of a chunk: this process's own, or a part of the table it keeps for several cards.
enum Room {
    Own(AnonMap),
    Shared(SharedMap),
}

impl Room {
    fn take(kept: Option<&Kept>, chunk: usize, bytes: u64, leave: &mut Admitted) -> Result<Self, String> {
        match kept {
            None => AnonMap::base_pages(bytes, leave).map(Self::Own),
            Some(kept) => kept.chunk(chunk, leave).map(Self::Shared),
        }
    }

    #[inline]
    fn as_slice(&self) -> &[u8] {
        match self {
            Self::Own(m) => m.as_slice(),
            Self::Shared(m) => m.as_slice(),
        }
    }

    fn as_mut_slice(&mut self) -> &mut [u8] {
        match self {
            Self::Own(m) => m.as_mut_slice(),
            Self::Shared(m) => m.as_mut_slice(),
        }
    }
}

enum ChunkState {
    Unloaded,
    Loaded {
        map: Room,
        bytes: usize,
        checksum: [u64; 2],
    },
    Corrupt,
}

pub(crate) struct ResidentBacking {
    pub(crate) layer_label: usize,
    pub(crate) dtype: RowDtype,
    pub(crate) head_dim: usize,
    pub(crate) split_parts: u64,
    pub(crate) shard_rows: u64,
    pub(crate) shards: Vec<ShardRef>,
    pub(crate) files: Arc<Vec<File>>,
    /// Where the table goes if several cards read it.
    pub(crate) kept: Option<Arc<Kept>>,
}

struct ResidentInner {
    chunks: Vec<RwLock<ChunkState>>,
    /// Several cards read this table: they learn from it which chunks are there.
    kept: Option<Arc<Kept>>,
    dtype: RowDtype,
    chunk_rows: u64,
    total_rows: u64,
    /// Bytes of a row as it is kept here: BF16, or FP8 codes.
    row_width: usize,
    layer_label: usize,
    loaded_chunks: AtomicU64,
    loaded_bytes: AtomicU64,
    corrupt_chunks: AtomicU64,
    load_finished: AtomicBool,
    /// Loading may begin.
    go: AtomicBool,
    stop: AtomicBool,
    stop_lock: Mutex<()>,
    stop_cv: Condvar,
}

impl ResidentInner {
    fn chunk_row_range(&self, chunk_idx: usize) -> (u64, u64) {
        let start = (chunk_idx as u64).saturating_mul(self.chunk_rows);
        let end = start.saturating_add(self.chunk_rows).min(self.total_rows);
        (start, end)
    }

    fn verify_chunk(&self, chunk_idx: usize) -> bool {
        let Some(slot) = self.chunks.get(chunk_idx) else {
            return true;
        };
        let mismatch = {
            let guard = slot.read().unwrap();
            match &*guard {
                ChunkState::Loaded { map, bytes, checksum } => {
                    let got = chunk_checksum(&map.as_slice()[..*bytes]);
                    if got != *checksum {
                        Some((*checksum, got, *bytes))
                    } else {
                        None
                    }
                }
                _ => None,
            }
        };
        let Some((expected, got, bytes)) = mismatch else {
            return true;
        };
        // Re-check under write lock and drop the bad mapping outside the lock.
        let dropped_map = {
            let mut guard = slot.write().unwrap();
            let bad_bytes = match &*guard {
                ChunkState::Loaded { map, bytes: b, checksum }
                    if *checksum == expected
                        && chunk_checksum(&map.as_slice()[..*b]) != *checksum =>
                {
                    Some(*b as u64)
                }
                _ => None,
            };
            bad_bytes.map(|b| {
                let old = std::mem::replace(&mut *guard, ChunkState::Corrupt);
                self.loaded_chunks.fetch_sub(1, Ordering::Relaxed);
                self.loaded_bytes.fetch_sub(b, Ordering::Relaxed);
                self.corrupt_chunks.fetch_add(1, Ordering::Relaxed);
                if let Some(kept) = &self.kept {
                    kept.damaged(chunk_idx);
                }
                old
            })
        };
        if let Some(old) = dropped_map {
            drop(old);
            let (start, end) = self.chunk_row_range(chunk_idx);
            eprintln!(
                "[gaudium] PLE L{}: checksum mismatch in RAM chunk {} (rows {}..{}, {} bytes, expected {:016x}{:016x}, got {:016x}{:016x}); dropped chunk to file reads",
                self.layer_label,
                chunk_idx,
                start,
                end,
                bytes,
                expected[0],
                expected[1],
                got[0],
                got[1],
            );
            return false;
        }
        true
    }

    fn wait_stop(&self, dur: Duration) -> bool {
        if self.stop.load(Ordering::Acquire) {
            return true;
        }
        let guard = self.stop_lock.lock().unwrap();
        if self.stop.load(Ordering::Acquire) {
            return true;
        }
        let _ = self.stop_cv.wait_timeout(guard, dur);
        self.stop.load(Ordering::Acquire)
    }
}

/// Chunked resident PLE table with a background loader and periodic checksum scrubber.
/// Dropping the last `Arc<ResidentTable>` stops the background thread and unmaps every chunk.
pub(crate) struct ResidentTable {
    inner: Arc<ResidentInner>,
    thread: Mutex<Option<JoinHandle<()>>>,
}

impl ResidentTable {
    /// How many leading chunks fit within `target_bytes` (charging exact base-page mapped sizes).
    // TODO(rusty-bends-overhaul): target chunk count never charges more mapped bytes than target_bytes and never exceeds total chunks.
    pub(crate) fn chunks_for_budget(
        total_rows: u64,
        row_width: usize,
        chunk_rows: u64,
        target_bytes: u64,
    ) -> usize {
        let chunk_rows = chunk_rows.max(1);
        let num_chunks = total_rows.div_ceil(chunk_rows) as usize;
        let mut used = 0u64;
        let mut count = 0usize;
        for c in 0..num_chunks {
            let start = (c as u64).saturating_mul(chunk_rows);
            let rows = total_rows.saturating_sub(start).min(chunk_rows);
            let raw = rows.saturating_mul(row_width as u64);
            let Some(mapped) = AnonMap::base_mapped_len(raw) else {
                break;
            };
            let Some(next) = used.checked_add(mapped) else {
                break;
            };
            if next > target_bytes {
                break;
            }
            used = next;
            count += 1;
        }
        count
    }

    /// Returns a shared `Arc<ResidentTable>` for `key` if one is already live in this process,
    /// otherwise spawns one background loader targeting up to `target_bytes`.
    pub(crate) fn open_or_start(
        key: TableKey,
        backing: ResidentBacking,
        activity: Arc<PleActivity>,
        target_bytes: u64,
        prefix_reserve: Option<u64>,
        chunk_rows: u64,
    ) -> Arc<Self> {
        Self::open_or_start_inner(key, backing, activity, target_bytes, prefix_reserve, chunk_rows, None)
    }

    #[cfg(test)]
    pub(crate) fn open_or_start_with_host(
        key: TableKey,
        backing: ResidentBacking,
        activity: Arc<PleActivity>,
        target_bytes: u64,
        prefix_reserve: Option<u64>,
        chunk_rows: u64,
        host: HostMemory,
    ) -> Arc<Self> {
        Self::open_or_start_inner(key, backing, activity, target_bytes, prefix_reserve, chunk_rows, Some(host))
    }

    /// The table of `key`, if this process has it.
    pub(crate) fn live(key: &TableKey) -> Option<Arc<Self>> {
        registry().lock().unwrap().get(key).and_then(Weak::upgrade)
    }

    pub(crate) fn open_or_start_inner(
        key: TableKey,
        backing: ResidentBacking,
        activity: Arc<PleActivity>,
        target_bytes: u64,
        prefix_reserve: Option<u64>,
        chunk_rows: u64,
        host_override: Option<HostMemory>,
    ) -> Arc<Self> {
        let mut map = registry().lock().unwrap();
        map.retain(|_, v| v.strong_count() > 0);
        if let Some(existing) = map.get(&key).and_then(Weak::upgrade) {
            return existing;
        }
        let table = Arc::new(Self::start_inner(
            backing,
            activity,
            target_bytes,
            prefix_reserve,
            chunk_rows,
            true,
            host_override,
        ));
        map.insert(key, Arc::downgrade(&table));
        table
    }

    #[cfg(test)]
    pub(crate) fn start_with_host(
        backing: ResidentBacking,
        activity: Arc<PleActivity>,
        target_bytes: u64,
        prefix_reserve: Option<u64>,
        chunk_rows: u64,
        pace_for_replies: bool,
        host: HostMemory,
    ) -> Self {
        Self::start_inner(backing, activity, target_bytes, prefix_reserve, chunk_rows, pace_for_replies, Some(host))
    }

    fn start_inner(
        backing: ResidentBacking,
        activity: Arc<PleActivity>,
        target_bytes: u64,
        prefix_reserve: Option<u64>,
        chunk_rows: u64,
        pace_for_replies: bool,
        host_override: Option<HostMemory>,
    ) -> Self {
        let total_rows = backing.shard_rows.saturating_mul(backing.split_parts);
        let row_width = backing.head_dim * backing.dtype.kept() as usize;
        let chunk_rows = chunk_rows.max(1);
        let num_chunks = total_rows.div_ceil(chunk_rows) as usize;
        let target_chunks = Self::chunks_for_budget(total_rows, row_width, chunk_rows, target_bytes);
        let chunks = (0..num_chunks).map(|_| RwLock::new(ChunkState::Unloaded)).collect();
        if let Some(kept) = &backing.kept {
            let _ = activity.group.set(Group::Keeper(Arc::clone(kept)));
        }
        let inner = Arc::new(ResidentInner {
            chunks,
            kept: backing.kept.clone(),
            dtype: backing.dtype,
            chunk_rows,
            total_rows,
            row_width,
            layer_label: backing.layer_label,
            loaded_chunks: AtomicU64::new(0),
            loaded_bytes: AtomicU64::new(0),
            corrupt_chunks: AtomicU64::new(0),
            load_finished: AtomicBool::new(target_chunks == 0),
            go: AtomicBool::new(backing.kept.is_none()),
            stop: AtomicBool::new(false),
            stop_lock: Mutex::new(()),
            stop_cv: Condvar::new(),
        });
        let thread = if target_chunks > 0 {
            let inner_bg = Arc::clone(&inner);
            let builder = thread::Builder::new().name(format!("ple-ram-L{}", backing.layer_label));
            threads::spawn_on(builder, move || {
                    lower_thread_priority();
                    background_load_and_scrub(
                        inner_bg,
                        backing,
                        activity,
                        target_chunks,
                        prefix_reserve,
                        pace_for_replies,
                        host_override,
                    );
                })
                .ok()
        } else {
            None
        };
        Self {
            inner,
            thread: Mutex::new(thread),
        }
    }

    /// Attempts to read `row` from RAM into `dst`, as BF16. Returns `true` on RAM hit.
    #[inline]
    pub(crate) fn try_read_row(&self, row: u64, dst: &mut [u8]) -> bool {
        let chunk_idx = (row / self.inner.chunk_rows) as usize;
        let Some(slot) = self.inner.chunks.get(chunk_idx) else {
            return false;
        };
        let guard = slot.read().unwrap();
        let ChunkState::Loaded { map, bytes, .. } = &*guard else {
            return false;
        };
        let in_chunk = (row % self.inner.chunk_rows) as usize;
        let off = in_chunk * self.inner.row_width;
        let end = off + self.inner.row_width;
        let bf16_width = self.inner.row_width / self.inner.dtype.kept() as usize * 2;
        if end > *bytes || dst.len() != bf16_width {
            return false;
        }
        kept_to_bf16(&self.inner.dtype, &map.as_slice()[off..end], dst);
        true
    }

    /// Where the process of a card finds this table, if it is one for several cards.
    pub(crate) fn place(&self) -> Option<String> {
        self.inner.kept.as_ref().map(|k| k.place())
    }

    /// Lets a table for several cards load: they all have their weights.
    pub(crate) fn begin(&self) {
        let _g = self.inner.stop_lock.lock().unwrap();
        self.inner.go.store(true, Ordering::Release);
        self.inner.stop_cv.notify_all();
    }

    pub(crate) fn loaded_chunks(&self) -> u64 {
        self.inner.loaded_chunks.load(Ordering::Relaxed)
    }

    pub(crate) fn total_chunks(&self) -> u64 {
        self.inner.chunks.len() as u64
    }

    pub(crate) fn loaded_bytes(&self) -> u64 {
        self.inner.loaded_bytes.load(Ordering::Relaxed)
    }

    pub(crate) fn corrupt_chunks(&self) -> u64 {
        self.inner.corrupt_chunks.load(Ordering::Relaxed)
    }

    #[cfg(test)]
    pub(crate) fn is_load_finished(&self) -> bool {
        self.inner.load_finished.load(Ordering::Acquire)
    }

    #[cfg(test)]
    pub(crate) fn verify_chunk(&self, chunk_idx: usize) -> bool {
        self.inner.verify_chunk(chunk_idx)
    }

    #[cfg(test)]
    pub(crate) fn wait_until_loaded(&self, timeout: Duration) -> bool {
        let start = Instant::now();
        while !self.is_load_finished() && start.elapsed() < timeout {
            thread::sleep(Duration::from_millis(2));
        }
        self.is_load_finished()
    }

    #[cfg(test)]
    pub(crate) fn corrupt_byte_for_test(&self, chunk_idx: usize, byte_off: usize) -> bool {
        let Some(slot) = self.inner.chunks.get(chunk_idx) else {
            return false;
        };
        let mut guard = slot.write().unwrap();
        if let ChunkState::Loaded { map, bytes, .. } = &mut *guard {
            if byte_off < *bytes {
                map.as_mut_slice()[byte_off] ^= 0x01;
                return true;
            }
        }
        false
    }
}

impl Drop for ResidentTable {
    fn drop(&mut self) {
        // TODO(rusty-bends-overhaul): stopping the background loader and joining its thread happens before any chunk AnonMap is unmapped.
        {
            let _g = self.inner.stop_lock.lock().unwrap();
            self.inner.stop.store(true, Ordering::Release);
            self.inner.stop_cv.notify_all();
        }
        if let Some(handle) = self.thread.lock().unwrap().take() {
            let _ = threads::wait(handle);
        }
    }
}

/// The BF16 bytes of a row as it is kept in memory.
#[inline]
fn kept_to_bf16(dtype: &RowDtype, kept: &[u8], dst: &mut [u8]) {
    match dtype {
        codes @ RowDtype::Fp8(_) => codes.to_bf16(kept, dst),
        RowDtype::Bf16 | RowDtype::F32 => dst.copy_from_slice(kept),
    }
}

/// The server's one table, as the process of a card reads it.
pub(crate) struct GroupTable {
    seen: Arc<Seen>,
    dtype: RowDtype,
    chunk_rows: u64,
    row_width: usize,
}

impl GroupTable {
    pub(crate) fn new(seen: Seen, dtype: RowDtype, chunk_rows: u64, row_width: usize, activity: &PleActivity) -> Self {
        let seen = Arc::new(seen);
        let _ = activity.group.set(Group::Reader(Arc::clone(&seen)));
        Self { seen, dtype, chunk_rows, row_width }
    }

    // TODO(rusty-bends-overhaul): a row comes whole from its own place in a chunk that is there, or not at all.
    #[inline]
    fn try_read_row(&self, row: u64, dst: &mut [u8]) -> bool {
        let Some(chunk) = self.seen.chunk((row / self.chunk_rows) as usize) else { return false };
        let off = (row % self.chunk_rows) as usize * self.row_width;
        let Some(kept) = chunk.get(off..off + self.row_width) else { return false };
        if dst.len() != self.row_width / self.dtype.kept() as usize * 2 {
            return false;
        }
        kept_to_bf16(&self.dtype, kept, dst);
        true
    }
}

/// A table in host memory: this process's own, or the one the server keeps for all cards.
pub(crate) enum InRam {
    Own(Arc<ResidentTable>),
    Group(GroupTable),
}

impl InRam {
    #[inline]
    pub(crate) fn try_read_row(&self, row: u64, dst: &mut [u8]) -> bool {
        match self {
            Self::Own(t) => t.try_read_row(row, dst),
            Self::Group(t) => t.try_read_row(row, dst),
        }
    }

    /// Chunks in memory, all chunks, bytes in memory, and damaged chunks.
    pub(crate) fn counts(&self) -> (u64, u64, u64, u64) {
        match self {
            Self::Own(t) => (t.loaded_chunks(), t.total_chunks(), t.loaded_bytes(), t.corrupt_chunks()),
            Self::Group(t) => (t.seen.loaded_chunks(), t.seen.chunks(), t.seen.loaded_bytes(), t.seen.damaged_chunks()),
        }
    }
}

fn lower_thread_priority() {
    #[cfg(target_os = "linux")]
    unsafe {
        unsafe extern "C" {
            fn setpriority(which: std::ffi::c_int, who: u32, prio: std::ffi::c_int) -> std::ffi::c_int;
        }
        // On Linux (NPTL), PRIO_PROCESS (0) with who=0 adjusts only the calling thread's niceness.
        let _ = setpriority(0, 0, 10);
    }
}

fn advise_chunk_willneed(backing: &ResidentBacking, start_row: u64, end_row: u64) {
    let raw_width = backing.head_dim as u64 * backing.dtype.size();
    let mut cur = start_row;
    while cur < end_row {
        let Ok((shard, local)) =
            resolve_q4_ple_shard(cur, backing.split_parts, backing.shard_rows)
        else {
            break;
        };
        let take = (end_row - cur).min(backing.shard_rows - local);
        let s = backing.shards[shard as usize];
        let at = s.offset + local * raw_width;
        let len = take * raw_width;
        advise(&backing.files[s.file], at, len, FileAdvice::WillNeed);
        cur += take;
    }
}

#[allow(clippy::too_many_arguments)]
fn load_chunk_worker(
    worker_id: usize,
    inner: &ResidentInner,
    backing: &ResidentBacking,
    activity: &PleActivity,
    target_chunks: usize,
    next_chunk: &AtomicUsize,
    stop_loading: &AtomicBool,
    paused_reason: &Mutex<Option<String>>,
    prefix_reserve: Option<u64>,
    pace_for_replies: bool,
    host_override: Option<&HostMemory>,
) {
    lower_thread_priority();
    let row_width = inner.row_width;
    let raw_width = backing.head_dim * backing.dtype.size() as usize;
    let slice_rows = (READ_SLICE_BYTES / raw_width.max(1)).max(1) as u64;
    let mut raw_buf = vec![0u8; slice_rows as usize * raw_width];
    let mut bf16_buf = if backing.dtype == RowDtype::F32 {
        vec![0u8; slice_rows as usize * row_width]
    } else {
        Vec::new()
    };

    loop {
        if inner.stop.load(Ordering::Acquire)
            || stop_loading.load(Ordering::Acquire)
            || crate::signals::term_requested()
        {
            return;
        }
        // Pause extra workers while any reply is active so decode keeps full core/bus headroom;
        // worker 0 continues loading in small slices between live disk misses.
        if pace_for_replies && worker_id > 0 && (activity.recent_disk_miss(150) || activity.recent_lookup(150)) {
            if inner.wait_stop(Duration::from_millis(25)) {
                return;
            }
            continue;
        }

        let chunk_idx = next_chunk.fetch_add(1, Ordering::Relaxed);
        if chunk_idx >= target_chunks {
            return;
        }
        let (start_row, end_row) = inner.chunk_row_range(chunk_idx);
        let chunk_rows = end_row.saturating_sub(start_row);
        if chunk_rows == 0 {
            continue;
        }
        let chunk_bytes = (chunk_rows * row_width as u64) as usize;
        let Some(mapped_bytes) = AnonMap::base_mapped_len(chunk_bytes as u64) else {
            stop_loading.store(true, Ordering::Release);
            let mut g = paused_reason.lock().unwrap();
            if g.is_none() {
                *g = Some("chunk size overflow".into());
            }
            return;
        };
        // Re-check live host/cgroup availability before admitting each chunk, keeping the full
        // load headroom (16 GiB) and any explicit prompt-cache reserve on every check.
        let mem = host_override.cloned().unwrap_or_else(HostMemory::read);
        let avail_for_ple = ple_storage::direct_ram_available(&mem, prefix_reserve);
        let reserved = ple_storage::direct_reserved_bytes(&mem, prefix_reserve);
        if mapped_bytes > avail_for_ple {
            let prompt_res = reserved.saturating_sub(crate::hostmem::ROOM);
            stop_loading.store(true, Ordering::Release);
            let mut g = paused_reason.lock().unwrap();
            if g.is_none() {
                *g = Some(format!(
                    "{:.2} GiB reserved for saved prompts + {:.0} GiB load headroom, {:.2} GiB left for PLE ({})",
                    prompt_res as f64 / (1u64 << 30) as f64,
                    crate::hostmem::ROOM as f64 / (1u64 << 30) as f64,
                    avail_for_ple as f64 / (1u64 << 30) as f64,
                    mem.describe()
                ));
            }
            return;
        }
        let mut leave = match mem.admit("resident PLE chunk", mapped_bytes) {
            Ok(l) => l,
            Err(why) => {
                stop_loading.store(true, Ordering::Release);
                let mut g = paused_reason.lock().unwrap();
                if g.is_none() {
                    *g = Some(why);
                }
                return;
            }
        };
        let mut map = match Room::take(inner.kept.as_deref(), chunk_idx, chunk_bytes as u64, &mut leave) {
            Ok(m) => m,
            Err(why) => {
                stop_loading.store(true, Ordering::Release);
                let mut g = paused_reason.lock().unwrap();
                if g.is_none() {
                    *g = Some(why);
                }
                return;
            }
        };

        // Issue asynchronous kernel readahead for this chunk's shard spans (overriding FADV_RANDOM)
        // only when no reply is actively missing rows on disk.
        if !pace_for_replies || !activity.recent_disk_miss(150) {
            advise_chunk_willneed(backing, start_row, end_row);
        }

        // Smaller read slices (1 MiB) while replies miss on disk keep live reads first in line
        // without halting table loading during a long first reply.
        let reply_slice_rows = ((1usize << 20) / row_width.max(1)).max(1) as u64;
        let mut hasher = ChunkHasher::new();
        let mut cur_row = start_row;
        let mut dst_off = 0usize;
        let mut io_failed = false;

        while cur_row < end_row {
            if inner.stop.load(Ordering::Acquire) || crate::signals::term_requested() {
                return;
            }
            let mut active_slice_rows = slice_rows;
            if pace_for_replies {
                if activity.recent_disk_miss(150) {
                    if worker_id > 0 {
                        if inner.wait_stop(Duration::from_millis(25)) {
                            return;
                        }
                        continue;
                    }
                    // Worker 0 keeps loading in 1 MiB slices between live disk misses so a long
                    // first reply steadily shifts from disk to RAM without starving live misses.
                    if activity.has_in_flight_miss() {
                        if inner.wait_stop(Duration::from_millis(4)) {
                            return;
                        }
                        if activity.has_in_flight_miss()
                            && inner.wait_stop(Duration::from_millis(8))
                        {
                            return;
                        }
                    } else if inner.wait_stop(Duration::from_millis(2)) {
                        return;
                    }
                    active_slice_rows = reply_slice_rows;
                } else if activity.recent_lookup(150) {
                    let delay = if worker_id == 0 { 2 } else { 25 };
                    if inner.wait_stop(Duration::from_millis(delay)) {
                        return;
                    }
                    if worker_id > 0 {
                        continue;
                    }
                }
            }
            let Ok((shard, local)) =
                resolve_q4_ple_shard(cur_row, backing.split_parts, backing.shard_rows)
            else {
                io_failed = true;
                break;
            };
            let take = (end_row - cur_row)
                .min(backing.shard_rows - local)
                .min(active_slice_rows) as usize;
            let s = backing.shards[shard as usize];
            let raw_len = take * raw_width;
            let raw_at = s.offset + local * raw_width as u64;
            let file = &backing.files[s.file];
            if let Err(e) = file.read_exact_at(&mut raw_buf[..raw_len], raw_at) {
                eprintln!(
                    "[gaudium] PLE L{}: background read failed at chunk {} row {}: {e}; leaving chunk on file reads",
                    inner.layer_label, chunk_idx, cur_row
                );
                io_failed = true;
                break;
            }
            let kept_len = take * row_width;
            let kept = if backing.dtype == RowDtype::F32 {
                backing.dtype.to_bf16(&raw_buf[..raw_len], &mut bf16_buf[..kept_len]);
                &bf16_buf[..kept_len]
            } else {
                &raw_buf[..raw_len]
            };
            hasher.update(kept);
            map.as_mut_slice()[dst_off..dst_off + kept_len].copy_from_slice(kept);
            dst_off += kept_len;
            cur_row += take as u64;
        }

        if io_failed {
            drop(map);
            if let Some(Err(e)) = inner.kept.as_ref().map(|k| k.forget(chunk_idx)) {
                eprintln!("[gaudium] PLE L{}: chunk {chunk_idx} keeps its memory: {e}", inner.layer_label);
            }
            continue;
        }
        let expected = hasher.finish();
        let actual = chunk_checksum(&map.as_slice()[..chunk_bytes]);
        if actual != expected {
            drop(map);
            *inner.chunks[chunk_idx].write().unwrap() = ChunkState::Corrupt;
            inner.corrupt_chunks.fetch_add(1, Ordering::Relaxed);
            if let Some(kept) = &inner.kept {
                kept.damaged(chunk_idx);
            }
            eprintln!(
                "[gaudium] PLE L{}: checksum mismatch immediately after loading chunk {} (rows {}..{}, expected {:016x}{:016x}, got {:016x}{:016x}); keeping chunk on file reads",
                inner.layer_label,
                chunk_idx,
                start_row,
                end_row,
                expected[0],
                expected[1],
                actual[0],
                actual[1],
            );
            continue;
        }
        *inner.chunks[chunk_idx].write().unwrap() = ChunkState::Loaded {
            map,
            bytes: chunk_bytes,
            checksum: expected,
        };
        if let Some(kept) = &inner.kept {
            kept.there(chunk_idx);
        }
        inner.loaded_chunks.fetch_add(1, Ordering::Relaxed);
        inner.loaded_bytes.fetch_add(chunk_bytes as u64, Ordering::Relaxed);
    }
}

fn background_load_and_scrub(
    inner: Arc<ResidentInner>,
    backing: ResidentBacking,
    activity: Arc<PleActivity>,
    target_chunks: usize,
    prefix_reserve: Option<u64>,
    pace_for_replies: bool,
    host_override: Option<HostMemory>,
) {
    while !inner.go.load(Ordering::Acquire) {
        if inner.wait_stop(Duration::from_millis(250)) {
            return;
        }
    }
    let start_time = Instant::now();
    let next_chunk = AtomicUsize::new(0);
    let stop_loading = AtomicBool::new(false);
    let paused_reason: Mutex<Option<String>> = Mutex::new(None);
    let n_workers = target_chunks.min(LOADER_THREADS).max(1);
    let host_ref = host_override.as_ref();

    if threads::scope(|s| {
        for worker_id in 1..n_workers {
            let inner_ref = &*inner;
            let backing_ref = &backing;
            let activity_ref = &*activity;
            let next_ref = &next_chunk;
            let stop_ref = &stop_loading;
            let paused_ref = &paused_reason;
            s.spawn(move || {
                load_chunk_worker(
                    worker_id,
                    inner_ref,
                    backing_ref,
                    activity_ref,
                    target_chunks,
                    next_ref,
                    stop_ref,
                    paused_ref,
                    prefix_reserve,
                    pace_for_replies,
                    host_ref,
                );
            });
        }
        load_chunk_worker(
            0,
            &inner,
            &backing,
            &activity,
            target_chunks,
            &next_chunk,
            &stop_loading,
            &paused_reason,
            prefix_reserve,
            pace_for_replies,
            host_ref,
        );
    }).is_err() {
        return;
    }

    if inner.stop.load(Ordering::Acquire) || crate::signals::term_requested() {
        return;
    }

    let paused_reason = paused_reason.into_inner().unwrap();
    inner.load_finished.store(true, Ordering::Release);
    let secs = start_time.elapsed().as_secs_f64();
    let loaded_bytes = inner.loaded_bytes.load(Ordering::Relaxed);
    let total_bytes = inner.total_rows.saturating_mul(inner.row_width as u64);
    let loaded_chunks = inner.loaded_chunks.load(Ordering::Relaxed);
    let total_chunks = inner.chunks.len() as u64;
    let gib = |b: u64| b as f64 / (1u64 << 30) as f64;
    let rate = if secs > 0.0 { gib(loaded_bytes) / secs } else { 0.0 };
    if let Some(reason) = paused_reason {
        eprintln!(
            "[gaudium] PLE L{}: background RAM load stopped at {:.2} of {:.2} GiB ({}/{} chunks in {:.2}s, {:.2} GiB/s; {}); remaining rows use parallel file reads",
            inner.layer_label,
            gib(loaded_bytes),
            gib(total_bytes),
            loaded_chunks,
            total_chunks,
            secs,
            rate,
            reason,
        );
    } else if loaded_chunks > 0 {
        eprintln!(
            "[gaudium] PLE L{}: background RAM load complete ({:.2}/{:.2} GiB, {}/{} chunks in {:.2}s, {:.2} GiB/s)",
            inner.layer_label,
            gib(loaded_bytes),
            gib(total_bytes),
            loaded_chunks,
            total_chunks,
            secs,
            rate,
        );
    }

    // Gentle periodic background checksum scrubber for non-ECC RAM integrity.
    if loaded_chunks == 0 {
        return;
    }
    let num_chunks = inner.chunks.len();
    let mut cursor = 0usize;
    while !inner.wait_stop(SCRUB_INTERVAL) {
        for _ in 0..num_chunks {
            if inner.stop.load(Ordering::Acquire) || crate::signals::term_requested() {
                return;
            }
            let idx = cursor;
            cursor = (cursor + 1) % num_chunks;
            let is_loaded = matches!(&*inner.chunks[idx].read().unwrap(), ChunkState::Loaded { .. });
            if is_loaded {
                inner.verify_chunk(idx);
                break;
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Persistent parallel disk I/O pool for uncached PLE rows
// ---------------------------------------------------------------------------

struct DiskJob {
    files: Arc<Vec<File>>,
    dtype: RowDtype,
    head_bytes: usize,
    row_bytes: usize,
    /// `(row, shard, file_idx, file_offset)` sorted by `(file_idx, file_offset)` for locality.
    items: Vec<(u64, u64, usize, u64)>,
    next: AtomicUsize,
    remaining_workers: AtomicUsize,
    /// Each participating worker deposits its `(item_indices, concatenated_bf16_bytes)` or first error.
    outputs: Vec<Mutex<Option<Result<(Vec<usize>, Vec<u8>), String>>>>,
    done_lock: Mutex<()>,
    done_cv: Condvar,
}

impl DiskJob {
    fn run_worker(&self, slot: usize) {
        let mut indices = Vec::new();
        let mut data = Vec::new();
        let mut stored = vec![0u8; self.row_bytes];
        let mut err: Option<String> = None;
        loop {
            let idx = self.next.fetch_add(1, Ordering::Relaxed);
            if idx >= self.items.len() {
                break;
            }
            let (row, shard, file_idx, at) = self.items[idx];
            let base = data.len();
            data.resize(base + self.head_bytes, 0);
            let dst = &mut data[base..base + self.head_bytes];
            let res = read_row_bf16_at(
                &self.files[file_idx],
                &self.dtype,
                at,
                row,
                shard,
                dst,
                &mut stored,
            );
            match res {
                Ok(()) => indices.push(idx),
                Err(e) => {
                    err = Some(e);
                    break;
                }
            }
        }
        *self.outputs[slot].lock().unwrap() = Some(match err {
            Some(e) => Err(e),
            None => Ok((indices, data)),
        });
        if self.remaining_workers.fetch_sub(1, Ordering::AcqRel) == 1 {
            let _g = self.done_lock.lock().unwrap();
            self.done_cv.notify_one();
        }
    }
}

struct PoolState {
    shutdown: bool,
    generation: u64,
    active_limit: usize,
    job: Option<Arc<DiskJob>>,
}

/// Persistent thread pool for parallel positioned reads of uncached PLE rows.
/// Avoids per-step OS thread spawn overhead on decode steps (16 rows for T=1, 128 for T=8).
pub(crate) struct PleIoPool {
    batch_lock: Mutex<()>,
    shared: Arc<(Mutex<PoolState>, Condvar)>,
    threads: Vec<JoinHandle<()>>,
}

impl PleIoPool {
    pub(crate) fn new(num_bg_threads: usize) -> Self {
        let count = num_bg_threads.clamp(1, 63);
        let shared = Arc::new((
            Mutex::new(PoolState {
                shutdown: false,
                generation: 0,
                active_limit: 0,
                job: None,
            }),
            Condvar::new(),
        ));
        let mut threads = Vec::with_capacity(count);
        for worker_id in 0..count {
            let shared_ref = Arc::clone(&shared);
            // A job waits for the workers `0..threads.len()`, so none may be missing among them.
            let builder = thread::Builder::new().name(format!("ple-io-{worker_id}"));
            let spawned = threads::spawn_on(builder, move || {
                    let mut seen_gen = 0u64;
                    let (lock, cv) = &*shared_ref;
                    loop {
                        let job = {
                            let mut st = lock.lock().unwrap();
                            loop {
                                if st.shutdown {
                                    return;
                                }
                                if st.generation != seen_gen {
                                    seen_gen = st.generation;
                                    if worker_id < st.active_limit {
                                        if let Some(j) = st.job.clone() {
                                            break j;
                                        }
                                    }
                                }
                                st = cv.wait(st).unwrap();
                            }
                        };
                        // Slot 0 belongs to the caller thread; pool workers take slots 1..=count.
                        job.run_worker(worker_id + 1);
                    }
                });
            match spawned {
                Ok(handle) => threads.push(handle),
                Err(_) => break,
            }
        }
        Self {
            batch_lock: Mutex::new(()),
            shared,
            threads,
        }
    }

    pub(crate) fn default_pool() -> Self {
        Self::new(DEFAULT_IO_THREADS)
    }

    /// Reads every `(row, shard, file_idx, file_offset)` in `items` in parallel, returning a flat
    /// buffer of `items.len() * head_bytes` in the order of `items`.
    pub(crate) fn read_parallel(
        &self,
        files: &Arc<Vec<File>>,
        dtype: &RowDtype,
        head_bytes: usize,
        row_bytes: usize,
        items: Vec<(u64, u64, usize, u64)>,
        worker_limit: usize,
    ) -> Result<Vec<u8>, String> {
        if items.is_empty() {
            return Ok(Vec::new());
        }
        // Issue readahead advice first so the kernel starts async page reads across all files.
        for &(_, _, file_idx, at) in &items {
            advise(&files[file_idx], at, row_bytes as u64, FileAdvice::WillNeed);
        }
        let max_workers = worker_limit.clamp(1, self.threads.len() + 1).min(items.len());
        if max_workers == 1 {
            let mut out = vec![0u8; items.len() * head_bytes];
            let mut stored = vec![0u8; row_bytes];
            for (k, &(row, shard, file_idx, at)) in items.iter().enumerate() {
                let dst = &mut out[k * head_bytes..(k + 1) * head_bytes];
                read_row_bf16_at(
                    &files[file_idx],
                    dtype,
                    at,
                    row,
                    shard,
                    dst,
                    &mut stored,
                )?;
            }
            return Ok(out);
        }

        let _batch_guard = self.batch_lock.lock().unwrap();
        let bg_workers = max_workers - 1;
        let n_items = items.len();
        let job = Arc::new(DiskJob {
            files: Arc::clone(files),
            dtype: *dtype,
            head_bytes,
            row_bytes,
            items,
            next: AtomicUsize::new(0),
            remaining_workers: AtomicUsize::new(max_workers),
            outputs: (0..max_workers).map(|_| Mutex::new(None)).collect(),
            done_lock: Mutex::new(()),
            done_cv: Condvar::new(),
        });
        {
            let (lock, cv) = &*self.shared;
            let mut st = lock.lock().unwrap();
            st.job = Some(Arc::clone(&job));
            st.active_limit = bg_workers;
            st.generation = st.generation.wrapping_add(1);
            cv.notify_all();
        }
        // Calling thread participates as slot 0 so zero latency is lost waiting on wakeup.
        job.run_worker(0);
        {
            let mut g = job.done_lock.lock().unwrap();
            while job.remaining_workers.load(Ordering::Acquire) > 0 {
                g = threads::wait_for_signal(&job.done_cv, g).ok_or(threads::Parked)?;
            }
        }
        {
            let (lock, _) = &*self.shared;
            lock.lock().unwrap().job = None;
        }
        let mut out = vec![0u8; n_items * head_bytes];
        for slot in &job.outputs {
            let res = slot
                .lock()
                .unwrap()
                .take()
                .ok_or_else(|| "PLE I/O worker missing result".to_string())??;
            let (indices, data) = res;
            for (j, item_idx) in indices.into_iter().enumerate() {
                out[item_idx * head_bytes..(item_idx + 1) * head_bytes]
                    .copy_from_slice(&data[j * head_bytes..(j + 1) * head_bytes]);
            }
        }
        Ok(out)
    }
}

impl Drop for PleIoPool {
    fn drop(&mut self) {
        {
            let (lock, cv) = &*self.shared;
            let mut st = lock.lock().unwrap();
            st.shutdown = true;
            st.job = None;
            cv.notify_all();
        }
        for h in self.threads.drain(..) {
            let _ = threads::wait(h);
        }
    }
}
