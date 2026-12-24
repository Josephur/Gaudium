//! Pipelined host-to-device weight upload.
//!
//! The link moves pinned host memory faster than one thread can copy a checkpoint into it, and a
//! copy-then-wait loop leaves the DMA idle during every copy and the host idle during every
//! transfer. [`H2dStreamer`] keeps both busy: the bytes are copied into a small ring of pinned
//! buffers by several threads, each filled piece is handed to the DMA at once without waiting for
//! it, and the only waits are for a ring buffer that is about to be reused while its last transfer
//! is still in flight (one device event per buffer).
//!
//! Bytes that are not in the page cache take a second path. Faulting a mapped checkpoint in
//! through the page cache reads the drive at roughly half of what it delivers to direct I/O, so a
//! large piece whose pages are mostly absent is read from its file with `O_DIRECT`, block-aligned,
//! by the same threads, straight into the pinned ring: no page cache, no second copy. Whether a
//! piece is in memory is asked of the kernel (`mincore`), and its file and offset come from this
//! process's own mapping table; anything that does not fit (no file behind the bytes, an
//! unsupported file system, a failed read) falls back to the copy from the mapping.

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::thread;
use std::time::Instant;

use crate::synapse::device::{DeviceEvent, HpuDevice, PinnedBuf};
use crate::synapse::ffi::SynapseError;

/// Default ring: four buffers of 64 MiB.
pub const RING_BUFS: usize = 4;
pub const RING_BUF_BYTES: usize = 64 * 1024 * 1024;
/// Pieces below this are copied on the calling thread.
const PAR_MIN_BYTES: usize = 4 * 1024 * 1024;
/// Pieces at least this large are candidates for a direct read.
const DIRECT_MIN_BYTES: usize = 8 * 1024 * 1024;
/// A piece is read directly when less than this share of its pages is in memory.
const DIRECT_RESIDENT_MAX: f64 = 0.5;
/// Alignment direct I/O needs for buffer address, file offset and length.
const BLOCK: usize = 4096;
/// Environment variable: `0` disables the direct-read path.
pub const DIRECT_ENV: &str = "GAUDIUM_UPLOAD_DIRECT";

/// Counters of one upload.
#[derive(Debug, Clone, Copy, Default)]
pub struct UploadStats {
    pub bytes: u64,
    pub transfers: u64,
    /// Host time copying into the pinned ring.
    pub copy_s: f64,
    /// Host time waiting for a ring buffer's transfer (incl. the final drain).
    pub wait_s: f64,
    /// Bytes read from their files with direct I/O instead of copied from the mapping.
    pub direct_bytes: u64,
    /// Host time in those direct reads.
    pub direct_s: f64,
}

pub struct H2dStreamer<'d> {
    dev: &'d HpuDevice,
    ring: Vec<PinnedBuf>,
    /// Completion marker of the last transfer queued from each ring buffer.
    events: Vec<DeviceEvent>,
    // Cumulative payload at each recorded event, excluding alignment gaps.
    // The busy flags alone determine when pinned memory is reusable.
    recorded_bytes: Vec<u64>,
    progress: crate::live_report::WeightUpload<'d>,
    busy: Vec<bool>,
    cur: usize,
    fill: usize,
    threads: usize,
    stats: UploadStats,
    poisoned: bool,
    /// Direct reads are possible: enabled, and the ring is block-aligned.
    direct: bool,
    direct_files: HashMap<PathBuf, Option<Arc<std::fs::File>>>,
    /// Chunk heads of the slice [`Self::put_sampled`] is staging now.
    tap: Option<ChunkHeads>,
}

/// The first bytes of every chunk of one uploaded slice, taken from the staging ring as the
/// upload fills it.
///
/// Some host tables are keyed by a hash over such samples of a matrix the load uploads anyway.
/// Taking them here costs one small copy per chunk; taking them from the mapping afterwards costs
/// a page fault per chunk and, for a matrix the upload read with direct I/O, a second read of the
/// drive. The samples stand for a slice only when [`Self::heads_of`] accepts it: the same
/// address and length as the uploaded one, every byte of it staged once and in order.
pub struct ChunkHeads {
    /// Address and length of the sampled slice.
    src: (usize, usize),
    step: usize,
    width: usize,
    /// Chunk `i`'s head at `[i * width..]`.
    heads: Vec<u8>,
    /// Bytes of the slice staged so far (the pieces arrive in order, each byte once).
    next: usize,
    ok: bool,
}

impl ChunkHeads {
    /// For `src` in chunks of `step` bytes, `width` bytes each (`0 < width <= step`).
    pub(crate) fn new(src: &[u8], step: usize, width: usize) -> Self {
        let ok = width > 0 && width <= step;
        // Each chunk contributes at most its own length, including the final partial chunk.
        let bytes = if ok {
            src.len() / step * width + (src.len() % step).min(width)
        } else {
            0
        };
        Self {
            src: (src.as_ptr() as usize, src.len()),
            step,
            width,
            heads: vec![0u8; bytes],
            next: 0,
            ok,
        }
    }

    /// The heads of `src` as an upload in pieces took them, all in order. `None` when they are not
    /// as many bytes as `src` has.
    pub(crate) fn taken(src: &[u8], step: usize, width: usize, heads: Vec<u8>) -> Option<Self> {
        let want = Self::new(src, step, width);
        (want.ok && want.heads.len() == heads.len()).then_some(Self { heads, next: src.len(), ..want })
    }

    /// `staged` = the ring's copy of the piece of the slice that starts at `piece`.
    // TODO(rusty-bends-overhaul): complete() only after the pieces covered [0, len) exactly once,
    // in order; every head byte then equals the slice's byte at the same offset.
    pub(crate) fn feed(&mut self, piece: *const u8, staged: &[u8]) {
        let off = (piece as usize).wrapping_sub(self.src.0);
        let in_order = off == self.next
            && off
                .checked_add(staged.len())
                .is_some_and(|end| end <= self.src.1);
        if !self.ok || !in_order {
            self.ok = false;
            return;
        }
        let end = off + staged.len();
        let mut i = off / self.step;
        while i * self.step < end {
            let c0 = i * self.step;
            let (lo, hi) = (c0.max(off), (c0 + self.width).min(end));
            if lo < hi {
                self.heads[i * self.width + (lo - c0)..i * self.width + (hi - c0)]
                    .copy_from_slice(&staged[lo - off..hi - off]);
            }
            i += 1;
        }
        self.next = end;
    }

    /// Every byte of the slice was staged, once and in order.
    pub fn complete(&self) -> bool {
        self.ok && self.next == self.src.1
    }

    /// `bytes[c * step..][..width]` (shorter at the end of `bytes`) for every chunk `c` of
    /// `bytes.chunks(step)`, in order, without reading `bytes`. `None` unless `bytes` is the
    /// sampled slice itself (address and length), the samples are complete and they hold this
    /// grid (`step` a multiple of the sampled step, `width` no more than the sampled width):
    /// the caller then reads `bytes`.
    pub fn heads_of(
        &self,
        bytes: &[u8],
        step: usize,
        width: usize,
    ) -> Option<impl Iterator<Item = &[u8]>> {
        let same = (bytes.as_ptr() as usize, bytes.len()) == self.src;
        if !same || !self.complete() || width == 0 || width > self.width {
            return None;
        }
        if step == 0 || !step.is_multiple_of(self.step) {
            return None;
        }
        let (len, every, w) = (self.src.1, step / self.step, self.width);
        Some((0..len.div_ceil(step)).map(move |c| {
            let at = c * every * w;
            &self.heads[at..at + width.min(len - c * step)]
        }))
    }

    /// Reads `probes` chunks of `bytes`, evenly spread and the last one included, and compares
    /// them with the samples: a check of the whole path (file, offsets, order) that costs a
    /// handful of pages.
    pub fn agrees_with(&self, bytes: &[u8], probes: usize) -> bool {
        let Some(heads) = self.heads_of(bytes, self.step, self.width) else {
            return false;
        };
        let chunks = bytes.len().div_ceil(self.step);
        let every = chunks.div_ceil(probes.max(1)).max(1);
        heads.enumerate().all(|(c, head)| {
            let at = c * self.step;
            (c % every != 0 && c + 1 != chunks) || head == &bytes[at..at + head.len()]
        })
    }
}

impl<'d> H2dStreamer<'d> {
    pub fn new(
        dev: &'d HpuDevice,
        bufs: usize,
        buf_bytes: usize,
        threads: usize,
    ) -> Result<Self, SynapseError> {
        let bufs = bufs.max(2);
        let mut ring = Vec::with_capacity(bufs);
        let mut events = Vec::with_capacity(bufs);
        for _ in 0..bufs {
            ring.push(dev.alloc_pinned(buf_bytes.max(4096))?);
            events.push(dev.create_event(false)?);
        }
        let aligned = ring.iter().all(|b| {
            (b.as_slice().as_ptr() as usize).is_multiple_of(BLOCK) && b.len() % BLOCK == 0
        });
        let enabled = std::env::var(DIRECT_ENV).map_or(true, |v| v.trim() != "0");
        Ok(Self {
            dev,
            ring,
            events,
            recorded_bytes: vec![0; bufs],
            progress: dev.live.weight_upload(),
            busy: vec![false; bufs],
            cur: 0,
            fill: 0,
            threads: threads.clamp(1, 16),
            stats: UploadStats::default(),
            poisoned: false,
            direct: aligned && enabled && O_DIRECT.is_some(),
            direct_files: HashMap::new(),
            tap: None,
        })
    }

    /// Copy threads for a host with `cores` logical CPUs: the staging copy is bound by memory
    /// traffic, so a few threads are enough and more only contend.
    pub fn default_threads() -> usize {
        thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(4)
            .clamp(1, 4)
    }

    fn is_poisoned(&self) -> bool {
        crate::core::qwen4::drain_poison_next(self.poisoned, !self.dev.is_undrained())
    }

    fn record_op(&mut self, ok: bool) {
        self.poisoned = crate::core::qwen4::drain_poison_next(self.poisoned, ok);
    }

    fn check_unpoisoned(&mut self) -> Result<(), SynapseError> {
        let poisoned = self.is_poisoned();
        self.poisoned = poisoned;
        if poisoned {
            return Err(SynapseError::Guard(
                "H2dStreamer is poisoned after an unconfirmed stream or event error".into(),
            ));
        }
        Ok(())
    }

    /// Queues `src` for `dst_hbm`. The bytes are staged before this returns (the caller may drop
    /// `src`); the transfers complete by [`Self::finish`].
    pub fn put(&mut self, src: &[u8], dst_hbm: u64) -> Result<(), SynapseError> {
        self.check_unpoisoned()?;
        if self.direct
            && src.len() >= DIRECT_MIN_BYTES
            && resident_fraction(src) < DIRECT_RESIDENT_MAX
        {
            if let Some((path, file_off, backing)) = mapped_backing(src) {
                if let Some(file) = self.direct_file(&path) {
                    if backing.covers(&file, file_off, src.len()) {
                        return self.put_direct(&file, file_off, src, dst_hbm);
                    }
                }
            }
        }
        if src.len() >= DIRECT_MIN_BYTES {
            // read through the page cache: let the kernel queue the whole piece at once
            crate::safetensors::advise_willneed(src);
        }
        self.put_copy(src, dst_hbm)
    }

    /// [`Self::put`] that also keeps the first `width` bytes of every `step`-byte chunk of `src`
    /// as staged (whichever way each piece reached the ring). The transfers are those of
    /// [`Self::put`]. `None`: the samples are not complete, and the caller reads `src` itself.
    pub(crate) fn put_sampled(
        &mut self,
        src: &[u8],
        dst_hbm: u64,
        step: usize,
        width: usize,
    ) -> Result<Option<ChunkHeads>, SynapseError> {
        self.tap = Some(ChunkHeads::new(src, step, width));
        let res = self.put(src, dst_hbm);
        let tap = self.tap.take();
        res?;
        Ok(tap.filter(ChunkHeads::complete))
    }

    /// The file behind `path` opened for direct I/O (`None`: not possible; remembered).
    fn direct_file(&mut self, path: &Path) -> Option<Arc<std::fs::File>> {
        if let Some(known) = self.direct_files.get(path) {
            return known.clone();
        }
        let opened = open_direct(path).map(Arc::new);
        self.direct_files.insert(path.to_path_buf(), opened.clone());
        opened
    }

    /// `src` = the mapping of `[file_off, file_off + src.len())` of `file`: the whole blocks are
    /// read from the file into the ring, the partial block at either end is copied from `src`.
    fn put_direct(
        &mut self,
        file: &std::fs::File,
        file_off: u64,
        src: &[u8],
        dst_hbm: u64,
    ) -> Result<(), SynapseError> {
        self.check_unpoisoned()?;
        let head = ((BLOCK as u64 - file_off % BLOCK as u64) % BLOCK as u64) as usize;
        let head = head.min(src.len());
        self.put_copy(&src[..head], dst_hbm)?;
        let body = (src.len() - head) / BLOCK * BLOCK;
        let mut done = 0usize;
        while done < body {
            let cap = self.ring[self.cur].len();
            if cap == 0 {
                return Err(SynapseError::InvalidArg(
                    "H2dStreamer::put_direct: pinned staging buffer is empty or abandoned".into(),
                ));
            }
            let fill = self.fill.next_multiple_of(BLOCK);
            if fill >= cap {
                self.advance()?;
                continue;
            }
            let n = (body - done).min(cap - fill);
            let at = head + done;
            let t0 = Instant::now();
            let threads = self.threads;
            let dst = &mut self.ring[self.cur].as_mut_slice()[fill..fill + n];
            if read_file_parallel(file, file_off + at as u64, dst, threads) {
                self.stats.direct_s += t0.elapsed().as_secs_f64();
                self.stats.direct_bytes += n as u64;
            } else {
                // the read failed: this piece comes from the mapping, and so does the rest
                copy_parallel(&src[at..at + n], dst, threads);
                self.stats.copy_s += t0.elapsed().as_secs_f64();
                self.direct = false;
            }
            if let Some(tap) = self.tap.as_mut() {
                tap.feed(src[at..].as_ptr(), dst);
            }
            self.dev
                .enqueue_h2d_pinned(&self.ring[self.cur], fill, n, dst_hbm + at as u64)?;
            self.busy[self.cur] = true;
            self.stats.transfers += 1;
            self.stats.bytes += n as u64;
            self.fill = fill + n;
            done += n;
            if !self.direct {
                return self.put_copy(&src[at + n..], dst_hbm + (at + n) as u64);
            }
        }
        let tail = head + body;
        self.put_copy(&src[tail..], dst_hbm + tail as u64)
    }

    /// Copies `src` into the ring and queues its transfers.
    fn put_copy(&mut self, src: &[u8], dst_hbm: u64) -> Result<(), SynapseError> {
        self.check_unpoisoned()?;
        if src.is_empty() {
            return Ok(());
        }
        let cap = self.ring[self.cur].len();
        if cap == 0 {
            return Err(SynapseError::InvalidArg(
                "H2dStreamer::put_copy: pinned staging buffer is empty or abandoned".into(),
            ));
        }
        let mut off = 0usize;
        while off < src.len() {
            if self.fill == cap {
                self.advance()?;
            }
            let n = (src.len() - off).min(cap - self.fill);
            let t0 = Instant::now();
            let fill = self.fill;
            let dst = &mut self.ring[self.cur].as_mut_slice()[fill..fill + n];
            copy_parallel(&src[off..off + n], dst, self.threads);
            self.stats.copy_s += t0.elapsed().as_secs_f64();
            if let Some(tap) = self.tap.as_mut() {
                tap.feed(src[off..].as_ptr(), dst);
            }
            self.dev
                .enqueue_h2d_pinned(&self.ring[self.cur], fill, n, dst_hbm + off as u64)?;
            self.busy[self.cur] = true;
            self.stats.transfers += 1;
            self.stats.bytes += n as u64;
            self.fill += n;
            off += n;
        }
        Ok(())
    }

    /// Closes the current ring buffer (marks its last transfer) and moves to the next one,
    /// waiting first if that one still has a transfer in flight.
    fn advance(&mut self) -> Result<(), SynapseError> {
        self.check_unpoisoned()?;
        if self.busy[self.cur] {
            // SAFETY: the H2D stream belongs to `self.dev`.
            let rec = unsafe { self.events[self.cur].record(self.dev.h2d_stream()) };
            self.record_op(rec.is_ok());
            rec?;
            self.recorded_bytes[self.cur] = self.stats.bytes;
        }
        self.cur = (self.cur + 1) % self.ring.len();
        self.fill = 0;
        if self.busy[self.cur] {
            let t0 = Instant::now();
            let sync = self.events[self.cur].synchronize();
            self.record_op(sync.is_ok());
            sync?;
            self.stats.wait_s += t0.elapsed().as_secs_f64();
            self.busy[self.cur] = false;
            self.progress.completed_through(self.recorded_bytes[self.cur]);
        }
        Ok(())
    }

    /// Waits for every queued transfer and returns the counters.
    pub fn finish(mut self) -> Result<UploadStats, SynapseError> {
        self.drain()?;
        self.check_unpoisoned()?;
        self.progress.completed_through(self.stats.bytes);
        Ok(self.stats)
    }

    fn drain(&mut self) -> Result<(), SynapseError> {
        let t0 = Instant::now();
        // SAFETY: the H2D stream belongs to `self.dev`.
        let res = unsafe { self.dev.sync_stream(self.dev.h2d_stream()) };
        self.stats.wait_s += t0.elapsed().as_secs_f64();
        let drain_ok = res.is_ok() && !self.dev.is_undrained();
        self.record_op(drain_ok);
        if !drain_ok {
            self.dev.mark_undrained();
            for (buf, &busy) in self.ring.iter_mut().zip(&self.busy) {
                if busy {
                    buf.leak_for_device_teardown();
                }
            }
            for ev in &mut self.events {
                ev.leak_for_device_teardown();
            }
        }
        self.busy.iter_mut().for_each(|b| *b = false);
        res
    }
}

impl Drop for H2dStreamer<'_> {
    fn drop(&mut self) {
        // Never free a pinned buffer a queued transfer still reads (error paths included).
        if self.busy.iter().any(|&b| b) {
            let _ = self.drain();
        }
    }
}

/// `O_DIRECT` of this target (`None`: no direct-read path).
#[cfg(all(target_os = "linux", any(target_arch = "x86_64", target_arch = "x86")))]
const O_DIRECT: Option<i32> = Some(0x4000);
#[cfg(all(target_os = "linux", target_arch = "aarch64"))]
const O_DIRECT: Option<i32> = Some(0x10000);
#[cfg(not(all(
    target_os = "linux",
    any(target_arch = "x86_64", target_arch = "x86", target_arch = "aarch64")
)))]
const O_DIRECT: Option<i32> = None;

fn open_direct(path: &Path) -> Option<std::fs::File> {
    use std::os::unix::fs::OpenOptionsExt;
    std::fs::OpenOptions::new()
        .read(true)
        .custom_flags(O_DIRECT?)
        .open(path)
        .ok()
}

/// Use the same cold-mapping rule for a synchronous Direct-SCAL upload.
/// Only the checked handle and the source byte offset leave this module.
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
pub(crate) fn cold_mapping(bytes:&[u8])->Option<(std::fs::File,u64)>{
    if bytes.len()<DIRECT_MIN_BYTES || std::env::var(DIRECT_ENV).is_ok_and(|v|v.trim()=="0")
        || resident_fraction(bytes)>=DIRECT_RESIDENT_MAX{return None}
    let (path,offset,identity)=mapped_backing(bytes)?;
    let file=open_direct(&path)?;
    identity.covers(&file,offset,bytes.len()).then_some((file,offset))
}

#[cfg(unix)]
unsafe extern "C" {
    fn mincore(addr: *mut std::ffi::c_void, length: usize, vec: *mut u8) -> i32;
}

/// Share of the pages of `bytes` that are in memory now; `1.0` when the kernel cannot tell (so
/// the caller keeps the plain copy).
pub fn resident_fraction(bytes: &[u8]) -> f64 {
    if bytes.is_empty() {
        return 1.0;
    }
    let start = (bytes.as_ptr() as usize) & !(BLOCK - 1);
    let end = (bytes.as_ptr() as usize + bytes.len()).next_multiple_of(BLOCK);
    let pages = (end - start) / BLOCK;
    let mut vec = vec![0u8; pages];
    // SAFETY: `[start, end)` is the page-rounded range of a live slice, and `vec` has one byte
    // per page of it; `mincore` only writes `vec`.
    let rc = unsafe {
        mincore(
            start as *mut std::ffi::c_void,
            end - start,
            vec.as_mut_ptr(),
        )
    };
    if rc != 0 {
        return 1.0;
    }
    vec.iter().filter(|&&b| b & 1 != 0).count() as f64 / pages as f64
}

/// A checkpoint or cache path may have been replaced since the mapping or
/// direct file was opened. Compare the actual handles before bypassing the map.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Backing {
    device: u64,
    inode: u64,
}

impl Backing {
    fn parse(device: &str, inode: &str) -> Option<Self> {
        let (major, minor) = device.split_once(':')?;
        let major = u64::from_str_radix(major, 16).ok()?;
        let minor = u64::from_str_radix(minor, 16).ok()?;
        let inode = inode.parse().ok()?;
        if major > 0xfff || minor > 0xfffff || inode == 0 {
            return None;
        }
        // Linux stat(2) encodes the 12-bit major between the two halves
        // of the minor. /proc/self/maps prints the two numbers separately.
        let device = (major << 8) | (minor & 255) | ((minor >> 8) << 20);
        Some(Self { device, inode })
    }

    // TODO(rusty-bends-overhaul): only a descriptor for the mapped file
    // covering the whole requested range may supply a direct read.
    fn covers(self, file: &std::fs::File, offset: u64, len: usize) -> bool {
        use std::os::unix::fs::MetadataExt;
        file.metadata().is_ok_and(|m| {
            m.dev() == self.device
                && m.ino() == self.inode
                && offset
                    .checked_add(len as u64)
                    .is_some_and(|end| end <= m.len())
        })
    }
}

fn parse_maps_line(line: &str) -> Option<(usize, usize, u64, &str, Backing)> {
    let mut it = line.splitn(6, ' ');
    let (range, _perms, offset, dev, inode) =
        (it.next()?, it.next()?, it.next()?, it.next()?, it.next()?);
    let path = it.next()?.trim_start();
    if !path.starts_with('/') || path.ends_with(" (deleted)") {
        return None;
    }
    let (a, b) = range.split_once('-')?;
    Some((
        usize::from_str_radix(a, 16).ok()?,
        usize::from_str_radix(b, 16).ok()?,
        u64::from_str_radix(offset, 16).ok()?,
        path,
        Backing::parse(dev, inode)?,
    ))
}

/// The file region a mapped slice shows: `(path, file offset of bytes[0])`. `None` when the
/// slice is not wholly inside one file-backed mapping of this process.
pub fn mapped_file_region(bytes: &[u8]) -> Option<(PathBuf, u64)> {
    mapped_backing(bytes).map(|(path, offset, _)| (path, offset))
}

fn mapped_backing(bytes: &[u8]) -> Option<(PathBuf, u64, Backing)> {
    let lo = bytes.as_ptr() as usize;
    let hi = lo.checked_add(bytes.len())?;
    let maps = std::fs::read_to_string("/proc/self/maps").ok()?;
    maps.lines()
        .filter_map(parse_maps_line)
        .find_map(|(a, b, off, path, backing)| {
            let delta = lo.checked_sub(a)?;
            (hi <= b).then_some(())?;
            Some((PathBuf::from(path), off.checked_add(delta as u64)?, backing))
        })
}

/// Fills `dst` from `file` at `offset` with `threads` positional readers (`dst.len()`, `offset`
/// and the buffer are block-aligned for a file opened with `O_DIRECT`). `false`: a read failed
/// or came up short, and `dst` must be filled another way.
pub fn read_file_parallel(
    file: &std::fs::File,
    offset: u64,
    dst: &mut [u8],
    threads: usize,
) -> bool {
    use std::os::unix::fs::FileExt;
    let fill = |part: &mut [u8], at: u64| -> bool {
        let mut got = 0usize;
        while got < part.len() {
            match file.read_at(&mut part[got..], at + got as u64) {
                Ok(0) | Err(_) => return false,
                Ok(n) => got += n,
            }
        }
        true
    };
    let n = dst.len();
    if threads <= 1 || n < PAR_MIN_BYTES {
        return fill(dst, offset);
    }
    let per = n.div_ceil(threads).next_multiple_of(BLOCK);
    thread::scope(|s| {
        let handles: Vec<_> = dst
            .chunks_mut(per)
            .enumerate()
            .map(|(i, part)| {
                let fill = &fill;
                s.spawn(move || fill(part, offset + (i * per) as u64))
            })
            .collect();
        handles.into_iter().all(|h| h.join().unwrap_or(false))
    })
}

/// `dst.copy_from_slice(src)` split over `threads` scoped threads for large pieces.
pub fn copy_parallel(src: &[u8], dst: &mut [u8], threads: usize) {
    debug_assert_eq!(src.len(), dst.len());
    let n = src.len();
    if threads <= 1 || n < PAR_MIN_BYTES {
        dst.copy_from_slice(src);
        return;
    }
    // whole pages per thread
    let per = n.div_ceil(threads).next_multiple_of(4096);
    thread::scope(|s| {
        for (d, c) in dst.chunks_mut(per).zip(src.chunks(per)) {
            s.spawn(move || d.copy_from_slice(c));
        }
    });
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn maps_lines_give_file_mappings_only() {
        let l = "7f10a0000000-7f10a4000000 r--p 00001000 103:02 5242881                   /data/model/L0_W_up.w8";
        assert_eq!(
            parse_maps_line(l),
            Some((
                0x7f10_a000_0000,
                0x7f10_a400_0000,
                0x1000,
                "/data/model/L0_W_up.w8",
                Backing {
                    device: 0x10302,
                    inode: 5242881
                },
            ))
        );
        // anonymous memory, special regions and malformed lines are not files
        for l in [
            "7f10a4000000-7f10a4021000 rw-p 00000000 00:00 0 ",
            "7ffc1a2b3000-7ffc1a2d4000 rw-p 00000000 00:00 0                          [stack]",
            "garbage",
            "7f10a0000000-7f10a4000000 r--p 00001000 103:02 99 /data/model (deleted)",
            "7f10a0000000-7f10a4000000 r--p 00001000 000:100000 99 /data/model",
            "7f10a0000000-7f10a4000000 r--p 00001000 1000:12 99 /data/model",
        ] {
            assert_eq!(parse_maps_line(l), None, "{l}");
        }
    }

    #[test]
    fn a_mapped_file_slice_is_found_with_its_offset_and_read_back_in_parallel() {
        let dir = std::env::temp_dir().join(format!("gaudium-direct-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("blob.bin");
        let n = PAR_MIN_BYTES + 3 * BLOCK;
        let data: Vec<u8> = (0..n).map(|i| (i * 7 % 253) as u8).collect();
        std::fs::write(&path, &data).unwrap();
        let map = crate::safetensors::MappedShard::open(&path).unwrap();
        let bytes = map.as_bytes();
        // a slice that starts inside the file keeps its file offset
        let (found, off) = mapped_file_region(&bytes[BLOCK + 5..]).expect("file-backed");
        assert_eq!(found.file_name(), path.file_name());
        assert_eq!(off, (BLOCK + 5) as u64);
        let (_, _, backing) = mapped_backing(bytes).expect("mapped file identity");
        let original = std::fs::File::open(&path).unwrap();
        assert!(backing.covers(&original, 0, bytes.len()));
        assert!(!backing.covers(&original, 1, bytes.len()));
        assert!(!backing.covers(&original, u64::MAX, 2));
        let other = dir.join("different");
        std::fs::write(&other, &data).unwrap();
        assert!(!backing.covers(&std::fs::File::open(&other).unwrap(), 0, bytes.len()));
        assert_eq!(
            Backing::parse("103:abcde", "11").unwrap().device,
            0xabc1_03de
        );
        // heap memory has no file behind it; touched pages are resident
        let heap = vec![1u8; 3 * BLOCK];
        assert!(mapped_file_region(&heap).is_none());
        assert_eq!(resident_fraction(&heap), 1.0);
        // positional parallel reads return exactly the file's bytes (plain open: the test
        // directory may not support direct I/O)
        let file = std::fs::File::open(&path).unwrap();
        for threads in [1usize, 3, 4] {
            let mut out = vec![0u8; PAR_MIN_BYTES];
            assert!(read_file_parallel(&file, BLOCK as u64, &mut out, threads));
            assert!(
                out == data[BLOCK..BLOCK + PAR_MIN_BYTES],
                "threads {threads}"
            );
        }
        // a read past the end of the file reports failure instead of leaving a hole
        let mut past = vec![0u8; 2 * BLOCK];
        assert!(!read_file_parallel(&file, (n - BLOCK) as u64, &mut past, 1));
        std::fs::rename(&other, &path).unwrap();
        assert!(mapped_backing(bytes).is_none());
        assert!(!backing.covers(&std::fs::File::open(&path).unwrap(), 0, bytes.len()));
        drop(map);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn parallel_copy_equals_a_plain_copy_for_every_split() {
        let n = PAR_MIN_BYTES + 12_345;
        let src: Vec<u8> = (0..n).map(|i| (i * 31 % 251) as u8).collect();
        for threads in [1usize, 2, 3, 4, 7] {
            let mut dst = vec![0u8; n];
            copy_parallel(&src, &mut dst, threads);
            assert!(dst == src, "threads {threads}");
        }
        // small pieces take the single-thread path
        let mut small = vec![0u8; 100];
        copy_parallel(&src[..100], &mut small, 4);
        assert_eq!(small, &src[..100]);
    }

    /// The definition: the first `width` bytes of every `step`-byte chunk.
    fn heads_read(bytes: &[u8], step: usize, width: usize) -> Vec<&[u8]> {
        bytes
            .chunks(step)
            .map(|c| &c[..c.len().min(width)])
            .collect()
    }

    fn pattern(n: usize) -> Vec<u8> {
        (0..n)
            .map(|i| (i.wrapping_mul(2654435761) >> 7) as u8)
            .collect()
    }

    #[test]
    fn a_short_final_sample_needs_only_the_remaining_bytes() {
        let data = [4, 5, 6];
        let mut tap = ChunkHeads::new(&data, usize::MAX, usize::MAX);
        tap.feed(data.as_ptr(), &data);
        assert!(tap.complete());
        assert_eq!(tap.heads, data);
        assert!(tap.agrees_with(&data, 1));
    }

    #[test]
    fn chunk_heads_are_the_chunk_prefixes_however_the_slice_is_split() {
        let (step, width) = (64usize, 8usize);
        for n in [0usize, 1, 7, 8, 63, 64, 65, 71, 72, 640, 645, 4096 + 3] {
            let data = pattern(n);
            for piece in [1usize, 3, 8, 61, 64, 67, 200, 5000] {
                let mut t = ChunkHeads::new(&data, step, width);
                assert_eq!(t.complete(), n == 0);
                for (i, c) in data.chunks(piece).enumerate() {
                    // (the staged copy lives elsewhere: only its bytes are read)
                    t.feed(data[i * piece..].as_ptr(), &c.to_vec());
                }
                assert!(t.complete(), "n {n} piece {piece}");
                // its own grid and every grid it holds
                for (s2, w2) in [(64, 8), (64, 5), (128, 8), (256, 1), (64 * 7, 3)] {
                    let got: Vec<&[u8]> = t.heads_of(&data, s2, w2).unwrap().collect();
                    assert_eq!(
                        got,
                        heads_read(&data, s2, w2),
                        "n {n} piece {piece} grid {s2}/{w2}"
                    );
                }
                assert!(t.agrees_with(&data, 4));
                // grids it does not hold
                for (s2, w2) in [(32, 8), (96, 8), (64, 9), (64, 0), (0, 8)] {
                    assert!(t.heads_of(&data, s2, w2).is_none());
                }
                // the same bytes elsewhere, a part of the slice, a longer slice: not the slice
                let copy = data.clone();
                assert!(n == 0 || t.heads_of(&copy, step, width).is_none());
                if n > 1 {
                    assert!(t.heads_of(&data[1..], step, width).is_none());
                    assert!(t.heads_of(&data[..n - 1], step, width).is_none());
                }
            }
        }
        // the real grid: 64 bytes every 16 KiB serve 64 every 64 KiB and 32 every 16 KiB
        let data = pattern(5 * (1 << 16) + 12_345);
        let mut t = ChunkHeads::new(&data, 1 << 14, 64);
        for (i, c) in data.chunks(100_003).enumerate() {
            t.feed(data[i * 100_003..].as_ptr(), c);
        }
        for (s2, w2) in [(1usize << 16, 64usize), (1 << 14, 32)] {
            let got: Vec<&[u8]> = t.heads_of(&data, s2, w2).unwrap().collect();
            assert_eq!(got, heads_read(&data, s2, w2));
        }
    }

    #[test]
    fn chunk_heads_of_a_slice_not_staged_once_in_order_are_refused() {
        let data = pattern(1000);
        let feed = |pieces: &[(usize, usize)]| {
            let mut t = ChunkHeads::new(&data, 64, 8);
            for &(at, n) in pieces {
                t.feed(data[at..].as_ptr(), &data[at..at + n]);
            }
            t
        };
        assert!(feed(&[(0, 400), (400, 600)]).complete());
        for bad in [
            &[(0, 400)][..],                 // short
            &[(0, 400), (500, 500)],         // a gap
            &[(0, 400), (300, 700)],         // an overlap
            &[(400, 600), (0, 400)],         // out of order
            &[(0, 400), (400, 600), (0, 0)], // a piece after the end, back at the start
            &[(0, 1000), (0, 1000)],         // twice
        ] {
            let t = feed(bad);
            assert!(!t.complete(), "{bad:?}");
            assert!(t.heads_of(&data, 64, 8).is_none(), "{bad:?}");
            assert!(!t.agrees_with(&data, 4), "{bad:?}");
        }
        // a piece that runs past the slice, a piece of other memory
        let mut t = ChunkHeads::new(&data[..500], 64, 8);
        t.feed(data.as_ptr(), &data[..600]);
        assert!(!t.complete());
        let other = pattern(1000);
        let mut t = ChunkHeads::new(&data, 64, 8);
        t.feed(other.as_ptr(), &other);
        assert!(!t.complete());
        // a width the chunks cannot hold
        for (s2, w2) in [(64usize, 0usize), (64, 65), (0, 0)] {
            let mut t = ChunkHeads::new(&data, s2, w2);
            t.feed(data.as_ptr(), &data);
            assert!(!t.complete());
        }
        // samples that do not read back from the slice are caught by the spot check
        let mut wrong = data.clone();
        wrong[960] ^= 1; // first byte of the last chunk
        let mut t = ChunkHeads::new(&data, 64, 8);
        t.feed(data.as_ptr(), &wrong);
        assert!(t.complete() && !t.agrees_with(&data, 1));
    }

    #[test]
    fn a_sampled_put_takes_the_heads_on_every_path_and_queues_the_same_transfers() {
        use crate::synapse::device::tests::{mock_api, mock_device, MockLog, MOCK};

        let dir = std::env::temp_dir().join(format!("gaudium-heads-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        // the slice starts and ends inside a block, and spans several ring buffers
        let (lead, n) = (BLOCK + 123, 9 * BLOCK + 777);
        let data = pattern(lead + n + 55);
        let path = dir.join("blob.bin");
        std::fs::write(&path, &data).unwrap();
        // a file whose reads come up short part of the way through the slice
        let short = dir.join("short.bin");
        std::fs::write(&short, &data[..lead + 5 * BLOCK]).unwrap();
        let map = crate::safetensors::MappedShard::open(&path).unwrap();
        let src = &map.as_bytes()[lead..lead + n];
        let (step, width) = (BLOCK / 4, 64usize);
        let want = heads_read(&data[lead..lead + n], step, width);

        let api = mock_api();
        let fresh = || {
            MOCK.with(|m| *m.borrow_mut() = MockLog::default());
            mock_device(Arc::clone(&api), 0)
        };
        for threads in [1usize, 3] {
            // the copy path, plain and sampled: the same transfers
            let dev = fresh();
            let mut plain = H2dStreamer::new(&dev, 2, 2 * BLOCK, threads).unwrap();
            plain.put(src, 0x1000).unwrap();
            let plain = plain.finish().unwrap();
            drop(dev);
            let dev = fresh();
            let mut s = H2dStreamer::new(&dev, 2, 2 * BLOCK, threads).unwrap();
            s.put(&data[..77], 0x10).unwrap(); // (the ring is part-filled when the slice arrives)
            let heads = s
                .put_sampled(src, 0x1000, step, width)
                .unwrap()
                .expect("complete");
            assert!(s.tap.is_none());
            let got: Vec<&[u8]> = heads.heads_of(src, step, width).unwrap().collect();
            assert_eq!(got, want, "copy, threads {threads}");
            assert!(heads.agrees_with(src, 16));
            let st = s.finish().unwrap();
            assert_eq!((st.bytes, st.direct_bytes), (plain.bytes + 77, 0));
            drop(dev);

            // the direct path (a plain open: the test directory may not support direct I/O):
            // head and tail from the mapping, whole blocks from the file
            let dev = fresh();
            let mut plain = H2dStreamer::new(&dev, 2, 2 * BLOCK, threads).unwrap();
            let file = std::fs::File::open(&path).unwrap();
            plain.direct = true;
            plain.put_direct(&file, lead as u64, src, 0x1000).unwrap();
            let plain = plain.finish().unwrap();
            drop(dev);
            let dev = fresh();
            let mut s = H2dStreamer::new(&dev, 2, 2 * BLOCK, threads).unwrap();
            s.direct = true;
            s.tap = Some(ChunkHeads::new(src, step, width));
            s.put_direct(&file, lead as u64, src, 0x1000).unwrap();
            assert!(s.direct);
            let heads = s.tap.take().unwrap();
            assert!(heads.complete());
            let got: Vec<&[u8]> = heads.heads_of(src, step, width).unwrap().collect();
            assert_eq!(got, want, "direct, threads {threads}");
            let st = s.finish().unwrap();
            assert_eq!(
                (st.bytes, st.transfers, st.direct_bytes),
                (plain.bytes, plain.transfers, plain.direct_bytes)
            );
            assert_eq!(st.direct_bytes, (8 * BLOCK) as u64);
            drop(dev);

            // a direct read that fails part of the way: the rest comes from the mapping
            let dev = fresh();
            let mut s = H2dStreamer::new(&dev, 2, 2 * BLOCK, threads).unwrap();
            s.direct = true;
            s.tap = Some(ChunkHeads::new(src, step, width));
            let file = std::fs::File::open(&short).unwrap();
            s.put_direct(&file, lead as u64, src, 0x1000).unwrap();
            assert!(!s.direct);
            let heads = s.tap.take().unwrap();
            assert!(heads.complete());
            let got: Vec<&[u8]> = heads.heads_of(src, step, width).unwrap().collect();
            assert_eq!(got, want, "fallback, threads {threads}");
            let st = s.finish().unwrap();
            assert_eq!(st.bytes, n as u64);
            assert!(st.direct_bytes > 0 && st.direct_bytes < (8 * BLOCK) as u64);
            drop(dev);
        }
        drop(map);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn upload_progress_follows_confirmed_markers_across_ring_wrap() {
        use crate::synapse::device::tests::{mock_api, mock_device, MockLog, MOCK};

        MOCK.with(|m| *m.borrow_mut() = MockLog::default());
        let dev = mock_device(mock_api(), 0);
        let mut s = H2dStreamer::new(&dev, 2, 4096, 1).unwrap();
        let mut submitted = 0;
        let mut confirmed = 0;
        for bytes in [11, 17, 4096, 23] {
            s.put(&vec![0xabu8; bytes], 0x1000).unwrap();
            assert_eq!(s.progress.confirmed_bytes(), confirmed);
            s.advance().unwrap();
            confirmed = submitted;
            submitted += bytes as u64;
            assert_eq!(s.progress.confirmed_bytes(), confirmed);
        }
        assert_eq!(s.finish().unwrap().bytes, submitted);
    }

    #[test]
    fn streamer_drain_failure_leaks_busy_buffers_and_marks_undrained() {
        use crate::synapse::device::tests::{mock_api, mock_device, MockLog, MOCK};

        let api = mock_api();

        // Case 1: `finish()` fails H2D stream sync after queueing into buffer 0; buffer 0 is
        // preserved (`host_frees == 1` only for the idle buffer 1) and all events stay unfreed.
        MOCK.with(|m| {
            let mut st = MockLog::default();
            st.fail_stream_sync = vec![(3, -1)];
            *m.borrow_mut() = st;
        });
        let dev1 = mock_device(Arc::clone(&api), 0);
        let mut s1 = H2dStreamer::new(&dev1, 2, 4096, 1).unwrap();
        s1.put(&[0xABu8; 128], 0x1000).unwrap();
        assert!(s1.finish().is_err());
        assert!(dev1.is_undrained());
        MOCK.with(|m| {
            let st = m.borrow();
            assert_eq!(st.host_frees, 1);
            assert_eq!(st.event_destroys, 0);
        });
        drop(dev1);

        // Case 2: dropping an un-finished streamer whose H2D drain fails preserves busy buffers
        // and events and marks the device undrained.
        MOCK.with(|m| {
            let mut st = MockLog::default();
            st.fail_stream_sync = vec![(3, -1)];
            *m.borrow_mut() = st;
        });
        let dev2 = mock_device(Arc::clone(&api), 0);
        let mut s2 = H2dStreamer::new(&dev2, 2, 4096, 1).unwrap();
        s2.put(&[0xCDu8; 128], 0x2000).unwrap();
        drop(s2);
        assert!(dev2.is_undrained());
        MOCK.with(|m| {
            let st = m.borrow();
            assert_eq!(st.host_frees, 1);
            assert_eq!(st.event_destroys, 0);
        });
        drop(dev2);

        // Case 3: `advance()` failing `synEventSynchronize` poisons the streamer so retrying `put`
        // refuses instead of overwriting the busy buffer; if H2D drain also fails on drop, both
        // busy buffers stay preserved.
        MOCK.with(|m| {
            let mut st = MockLog::default();
            st.fail_event_sync = Some(-1);
            st.fail_stream_sync = vec![(3, -1)];
            *m.borrow_mut() = st;
        });
        let dev3 = mock_device(Arc::clone(&api), 0);
        let mut s3 = H2dStreamer::new(&dev3, 2, 4096, 1).unwrap();
        s3.put(&[0x11u8; 4096], 0x3000).unwrap();
        s3.put(&[0x22u8; 4096], 0x4000).unwrap();
        assert!(s3.put(&[0x33u8; 64], 0x5000).is_err());
        assert_eq!(s3.progress.confirmed_bytes(), 0);
        assert!(matches!(
            s3.put(&[0x44u8; 64], 0x6000),
            Err(SynapseError::Guard(_))
        ));
        drop(s3);
        assert!(dev3.is_undrained());
        MOCK.with(|m| {
            let st = m.borrow();
            assert_eq!(st.host_frees, 0);
            assert_eq!(st.event_destroys, 0);
        });
        drop(dev3);

        // Case 4: `advance()` failure keeps `H2dStreamer` stickily poisoned across `finish()`
        // even when the final H2D stream sync itself succeeds.
        MOCK.with(|m| {
            let mut st = MockLog::default();
            st.fail_event_sync = Some(-1);
            *m.borrow_mut() = st;
        });
        let dev4 = mock_device(api, 0);
        let mut s4 = H2dStreamer::new(&dev4, 2, 4096, 1).unwrap();
        s4.put(&[0x11u8; 4096], 0x3000).unwrap();
        s4.put(&[0x22u8; 4096], 0x4000).unwrap();
        assert!(s4.put(&[0x33u8; 64], 0x5000).is_err());
        assert!(matches!(s4.finish(), Err(SynapseError::Guard(_))));
        drop(dev4);
    }
}
