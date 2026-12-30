//! The upload pipeline: a ring of pinned buffers that host threads fill while the card copies.

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::thread;
use std::time::Instant;

use crate::synapse::device::{DeviceEvent, HpuDevice, PinnedBuf};
use crate::synapse::ffi::SynapseError;

use super::direct_io::{
    copy_parallel, mapped_backing, open_direct, read_file_parallel, resident_fraction, O_DIRECT,
};
use super::*;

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
    pub(super) progress: crate::live_report::WeightUpload<'d>,
    busy: Vec<bool>,
    cur: usize,
    fill: usize,
    threads: usize,
    stats: UploadStats,
    poisoned: bool,
    /// Direct reads are possible: enabled, and the ring is block-aligned.
    pub(super) direct: bool,
    direct_files: HashMap<PathBuf, Option<Arc<std::fs::File>>>,
    /// Chunk heads of the slice [`Self::put_sampled`] is staging now.
    pub(super) tap: Option<ChunkHeads>,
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
    pub(super) src: (usize, usize),
    pub(super) step: usize,
    pub(super) width: usize,
    /// Chunk `i`'s head at `[i * width..]`.
    pub(super) heads: Vec<u8>,
    /// Bytes of the slice staged so far (the pieces arrive in order, each byte once).
    next: usize,
    ok: bool,
}

impl ChunkHeads {
    /// For `src` in chunks of `step` bytes, `width` bytes each (`0 < width <= step`).
    pub fn new(src: &[u8], step: usize, width: usize) -> Self {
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
    pub fn taken(src: &[u8], step: usize, width: usize, heads: Vec<u8>) -> Option<Self> {
        let want = Self::new(src, step, width);
        (want.ok && want.heads.len() == heads.len()).then_some(Self { heads, next: src.len(), ..want })
    }

    /// `staged` = the ring's copy of the piece of the slice that starts at `piece`.
    // TODO(rusty-bends-overhaul): complete() only after the pieces covered [0, len) exactly once,
    // in order; every head byte then equals the slice's byte at the same offset.
    pub fn feed(&mut self, piece: *const u8, staged: &[u8]) {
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
    pub fn put_sampled(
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
    pub(super) fn put_direct(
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
            if read_file_parallel(file, file_off + at as u64, dst, threads)
                .map_err(|e| SynapseError::InvalidArg(e.to_string()))?
            {
                self.stats.direct_s += t0.elapsed().as_secs_f64();
                self.stats.direct_bytes += n as u64;
            } else {
                // the read failed: this piece comes from the mapping, and so does the rest
                copy_parallel(&src[at..at + n], dst, threads)
                    .map_err(|e| SynapseError::InvalidArg(e.to_string()))?;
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
            copy_parallel(&src[off..off + n], dst, self.threads)
                .map_err(|e| SynapseError::InvalidArg(e.to_string()))?;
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
    pub(super) fn advance(&mut self) -> Result<(), SynapseError> {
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
