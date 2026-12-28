//! Device-to-host and host-to-device ring transfer loops (`d2h`/`h2d`), multi-threaded
//! host copy workers (`run_jobs`), and non-temporal streaming copy (`stream_copy`).

use std::thread;
use std::time::Instant;

use crate::synapse::device::HpuDevice;
use crate::synapse::ffi::SynapseError;
use crate::verified::{
    xf_buf_full, xf_cmd_joins, xf_next_buf, xf_part_full, xf_part_take, xf_take,
};

use super::*;

impl XferRing {
    /// Copies device memory to host memory. `stop` is asked before the copy starts and whenever
    /// a ring buffer is full: once it says yes nothing more is enqueued, the transfers in flight
    /// are waited for, and what they brought is left in the ring. Returns how many pieces (from
    /// the start of `pieces`) are complete in host memory; every byte this call enqueued is
    /// synchronised when it returns, also on an error.
    ///
    /// # Safety
    /// Every piece's `host` range must be valid for writes of `len` bytes for the whole call,
    /// and no two pieces' host ranges may overlap. The device ranges must lie inside live
    /// allocations of `dev`, and nothing may be writing them.
    pub unsafe fn d2h(
        &mut self,
        dev: &HpuDevice,
        pieces: &[Piece],
        stop: &mut dyn FnMut() -> bool,
    ) -> Result<(usize, XferStats), SynapseError> {
        if self.is_poisoned(dev) {
            self.preserve_for_teardown();
            return Err(SynapseError::Guard(
                "xfer ring cannot run while device stream drainage is unconfirmed".into(),
            ));
        }
        let run_res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let link = DevLink {
                dev,
                events: &self.events,
            };
            // SAFETY: the caller's contract.
            unsafe { self.d2h_on(&link, pieces, stop) }
        }));
        let res = match run_res {
            Ok(r) => r,
            Err(panic) => {
                // SAFETY: `d2h_stream()` is owned by `dev`.
                let sync_res = unsafe { dev.sync_stream(dev.d2h_stream()) };
                let drain_ok = sync_res.is_ok() && !dev.is_undrained();
                if crate::core::qwen4::drain_poison_next(self.poisoned, drain_ok) {
                    self.preserve_for_teardown();
                }
                std::panic::resume_unwind(panic);
            }
        };
        if dev.is_undrained() {
            self.preserve_for_teardown();
        }
        res
    }

    /// [`Self::d2h`] over any [`Link`].
    ///
    /// # Safety
    /// As [`Self::d2h`].
    pub(super) unsafe fn d2h_on<L: Link>(
        &self,
        link: &L,
        pieces: &[Piece],
        stop: &mut dyn FnMut() -> bool,
    ) -> Result<(usize, XferStats), SynapseError> {
        let t0 = Instant::now();
        let n = self.bufs.len();
        let cap = self.buf_bytes;
        let mut stats = XferStats::default();
        let mut busy = vec![false; n];
        let mut jobs: Vec<Vec<Job>> = vec![Vec::new(); n];
        // pieces complete once this buffer and every one before it are copied out
        let mut ends = vec![0usize; n];
        let mut cmds: Vec<(u64, usize, usize)> = Vec::new(); // (device, ring offset, bytes)
        let (mut cur, mut fill) = (0usize, 0usize);
        // pieces whose last byte has a place in the ring / whose bytes are in host memory
        let (mut placed, mut done) = (0usize, 0usize);
        let mut res: Result<(), SynapseError> = Ok(());
        let mut stopped = stop();

        'pieces: for (i, piece) in pieces.iter().enumerate() {
            if stopped {
                break;
            }
            let mut off = 0usize;
            while off < piece.len {
                if xf_buf_full(fill as u64, cap as u64) {
                    // the buffer is full: hand it to the link and take the next one
                    ends[cur] = placed;
                    if let Err(e) = self.close_d2h(link, cur, &mut cmds, &mut busy, &mut stats) {
                        res = Err(e);
                        break 'pieces;
                    }
                    cur = xf_next_buf(cur as u64, n as u64) as usize;
                    fill = 0;
                    if busy[cur] {
                        match self.drain_d2h(link, cur, &mut jobs[cur], &mut stats, stop) {
                            Ok(true) => {
                                busy[cur] = false;
                                done = ends[cur];
                            }
                            Ok(false) => {
                                stopped = true;
                                break 'pieces;
                            }
                            Err(e) => {
                                res = Err(e);
                                break 'pieces;
                            }
                        }
                    }
                    if stop() {
                        stopped = true;
                        break 'pieces;
                    }
                }
                // what is left of the piece, and no more than the buffer has room for
                let take = xf_take(piece.len as u64, off as u64, cap as u64, fill as u64) as usize;
                let dev_addr = piece.dev + off as u64;
                match cmds.last_mut() {
                    Some((d, r, l))
                        if xf_cmd_joins(*d, *l as u64, dev_addr, *r as u64, fill as u64) =>
                    {
                        *l += take
                    }
                    _ => cmds.push((dev_addr, fill, take)),
                }
                jobs[cur].push(Job {
                    // SAFETY: `fill + take <= cap`, inside the ring buffer
                    // (`xf_take_within_buffer`).
                    ring: unsafe { self.bufs[cur].ptr().add(fill) },
                    // SAFETY: `off + take <= piece.len`, inside the piece's host range
                    // (`xf_take_within_piece`).
                    host: unsafe { piece.host.add(off) },
                    len: take,
                });
                fill += take;
                off += take;
                stats.bytes += take as u64;
            }
            placed = i + 1;
        }
        if res.is_ok() && !stopped {
            // hand over what is left, then copy out every buffer in the order they were queued
            ends[cur] = placed;
            res = self.close_d2h(link, cur, &mut cmds, &mut busy, &mut stats);
            let mut b = cur;
            for _ in 0..n {
                b = xf_next_buf(b as u64, n as u64) as usize;
                if busy[b] {
                    match self.drain_d2h(link, b, &mut jobs[b], &mut stats, stop) {
                        Ok(true) => {
                            busy[b] = false;
                            done = ends[b];
                        }
                        Ok(false) => {
                            stopped = true;
                            break;
                        }
                        Err(e) => {
                            res = Err(e);
                            break;
                        }
                    }
                }
            }
        }
        if res.is_err() || stopped {
            // whatever was enqueued must not be in flight when the caller frees host memory or
            // the ring is used again; its bytes stay in the ring and count for nothing
            let t1 = Instant::now();
            let synced = link.drain(true);
            stats.wait_s += t1.elapsed().as_secs_f64();
            if res.is_ok() {
                res = synced;
            }
        }
        stats.wall_s = t0.elapsed().as_secs_f64();
        res.map(|()| (done, stats))
    }

    /// Enqueues the commands of buffer `b` and marks its end on the stream.
    fn close_d2h<L: Link>(
        &self,
        link: &L,
        b: usize,
        cmds: &mut Vec<(u64, usize, usize)>,
        busy: &mut [bool],
        stats: &mut XferStats,
    ) -> Result<(), SynapseError> {
        if cmds.is_empty() {
            return Ok(());
        }
        let base = self.bufs[b].ptr();
        for &(dev_addr, ring_off, len) in cmds.iter() {
            // SAFETY: `ring_off + len` lies inside ring buffer `b`, which stays live until the
            // copy has been waited for.
            unsafe { link.enqueue_d2h(dev_addr, len as u64, base.add(ring_off))? };
            stats.commands += 1;
        }
        cmds.clear();
        link.mark(b, true)?;
        busy[b] = true;
        Ok(())
    }

    /// Waits for buffer `b`'s transfers and copies its bytes out to host memory, asking `stop`
    /// between slices of the copy. `Ok(false)`: it said yes and the rest was left in the ring.
    fn drain_d2h<L: Link>(
        &self,
        link: &L,
        b: usize,
        jobs: &mut Vec<Job>,
        stats: &mut XferStats,
        stop: &mut dyn FnMut() -> bool,
    ) -> Result<bool, SynapseError> {
        let t0 = Instant::now();
        let res = link.wait(b);
        stats.wait_s += t0.elapsed().as_secs_f64();
        let mut whole = true;
        if res.is_ok() {
            let t1 = Instant::now();
            let slice = STOP_CHECK_BYTES * (self.save_threads / COPY_THREADS).max(1);
            let mut from = 0usize;
            while from < jobs.len() {
                if stop() {
                    whole = false;
                    break;
                }
                let (mut to, mut bytes) = (from, 0usize);
                while to < jobs.len() && (bytes == 0 || bytes + jobs[to].len <= slice) {
                    bytes += jobs[to].len;
                    to += 1;
                }
                // SAFETY: the transfers into the ring buffer are complete; the host ranges are
                // the caller's (`d2h`'s contract).
                unsafe { run_jobs(&jobs[from..to], self.save_threads, true) };
                from = to;
            }
            stats.copy_s += t1.elapsed().as_secs_f64();
        }
        jobs.clear();
        res.map(|()| whole)
    }

    /// Copies host memory to device memory. Every transfer is complete when this returns.
    ///
    /// # Safety
    /// Every piece's `host` range must be valid for reads of `len` bytes for the whole call.
    /// The device ranges must lie inside live allocations of `dev`, and nothing may be reading
    /// or writing them.
    pub unsafe fn h2d(
        &mut self,
        dev: &HpuDevice,
        pieces: &[Piece],
    ) -> Result<XferStats, SynapseError> {
        if self.is_poisoned(dev) {
            self.preserve_for_teardown();
            return Err(SynapseError::Guard(
                "xfer ring cannot run while device stream drainage is unconfirmed".into(),
            ));
        }
        let run_res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let link = DevLink {
                dev,
                events: &self.events,
            };
            // SAFETY: the caller's contract.
            unsafe { self.h2d_on(&link, pieces) }
        }));
        let res = match run_res {
            Ok(r) => r,
            Err(panic) => {
                // SAFETY: `h2d_stream()` is owned by `dev`.
                let sync_res = unsafe { dev.sync_stream(dev.h2d_stream()) };
                let drain_ok = sync_res.is_ok() && !dev.is_undrained();
                if crate::core::qwen4::drain_poison_next(self.poisoned, drain_ok) {
                    self.preserve_for_teardown();
                }
                std::panic::resume_unwind(panic);
            }
        };
        if dev.is_undrained() {
            self.preserve_for_teardown();
        }
        res
    }

    /// [`Self::h2d`] over any [`Link`].
    ///
    /// # Safety
    /// As [`Self::h2d`].
    pub(super) unsafe fn h2d_on<L: Link>(
        &self,
        link: &L,
        pieces: &[Piece],
    ) -> Result<XferStats, SynapseError> {
        let t0 = Instant::now();
        let n = self.bufs.len();
        let cap = self.buf_bytes;
        let mut stats = XferStats::default();
        let mut busy = vec![false; n];
        let mut jobs: Vec<Job> = Vec::new();
        let mut cmds: Vec<(u64, usize, usize)> = Vec::new();
        let (mut cur, mut fill) = (0usize, 0usize);
        let mut res: Result<(), SynapseError> = Ok(());

        'pieces: for piece in pieces {
            let mut off = 0usize;
            while off < piece.len {
                if xf_buf_full(fill as u64, cap as u64) {
                    if let Err(e) =
                        self.close_h2d(link, cur, &mut jobs, &mut cmds, &mut busy, &mut stats)
                    {
                        res = Err(e);
                        break 'pieces;
                    }
                    cur = xf_next_buf(cur as u64, n as u64) as usize;
                    fill = 0;
                    if busy[cur] {
                        let t1 = Instant::now();
                        let r = link.wait(cur);
                        stats.wait_s += t1.elapsed().as_secs_f64();
                        busy[cur] = false;
                        if let Err(e) = r {
                            res = Err(e);
                            break 'pieces;
                        }
                    }
                }
                let take = xf_take(piece.len as u64, off as u64, cap as u64, fill as u64) as usize;
                let dev_addr = piece.dev + off as u64;
                match cmds.last_mut() {
                    Some((d, r, l))
                        if xf_cmd_joins(*d, *l as u64, dev_addr, *r as u64, fill as u64) =>
                    {
                        *l += take
                    }
                    _ => cmds.push((dev_addr, fill, take)),
                }
                jobs.push(Job {
                    // SAFETY: as in `d2h`.
                    ring: unsafe { self.bufs[cur].ptr().add(fill) },
                    host: unsafe { piece.host.add(off) },
                    len: take,
                });
                fill += take;
                off += take;
                stats.bytes += take as u64;
            }
        }
        if res.is_ok() {
            res = self.close_h2d(link, cur, &mut jobs, &mut cmds, &mut busy, &mut stats);
        }
        // Everything queued must be on the device before a launch reads it (and before the
        // ring is reused or freed).
        let t1 = Instant::now();
        let synced = link.drain(false);
        stats.wait_s += t1.elapsed().as_secs_f64();
        stats.wall_s = t0.elapsed().as_secs_f64();
        res.and(synced).map(|()| stats)
    }

    /// Fills buffer `b` from host memory, enqueues its commands and marks its end.
    fn close_h2d<L: Link>(
        &self,
        link: &L,
        b: usize,
        jobs: &mut Vec<Job>,
        cmds: &mut Vec<(u64, usize, usize)>,
        busy: &mut [bool],
        stats: &mut XferStats,
    ) -> Result<(), SynapseError> {
        if cmds.is_empty() {
            return Ok(());
        }
        let t0 = Instant::now();
        // SAFETY: no transfer reads buffer `b` now (it was waited for before it was refilled);
        // the host ranges are the caller's (`h2d`'s contract).
        unsafe { run_jobs(jobs, self.threads, false) };
        stats.copy_s += t0.elapsed().as_secs_f64();
        jobs.clear();
        let base = self.bufs[b].ptr();
        for &(dev_addr, ring_off, len) in cmds.iter() {
            // SAFETY: `ring_off + len` lies inside ring buffer `b`, which is not refilled before
            // the copy has been waited for.
            unsafe { link.enqueue_h2d(base.add(ring_off), len as u64, dev_addr)? };
            stats.commands += 1;
        }
        cmds.clear();
        link.mark(b, false)?;
        busy[b] = true;
        Ok(())
    }
}

/// Runs the host copies of one ring buffer on up to `threads` threads. `to_host`: ring to host
/// memory, else host memory to ring.
///
/// # Safety
/// Every job's two ranges must be valid (the destination for writes) and disjoint from every
/// other job's destination.
pub(super) unsafe fn run_jobs(jobs: &[Job], threads: usize, to_host: bool) {
    let total: usize = jobs.iter().map(|j| j.len).sum();
    let copy = |j: &Job| {
        // SAFETY: the caller's contract.
        unsafe {
            if to_host {
                stream_copy(j.ring as *const u8, j.host, j.len);
            } else {
                stream_copy(j.host as *const u8, j.ring, j.len);
            }
        }
    };
    if threads <= 1 || total < PAR_MIN_BYTES {
        jobs.iter().for_each(copy);
        return;
    }
    // Shares of whole pages (any share is correct: it only spreads the work); a job larger
    // than what is left of a share is cut, and the last thread takes whatever is left.
    let share = total.div_ceil(threads).next_multiple_of(4096);
    let mut parts: Vec<Vec<Job>> = vec![Vec::new(); threads];
    let (mut t, mut used) = (0usize, 0usize);
    for j in jobs {
        let mut off = 0usize;
        while off < j.len {
            if xf_part_full(used as u64, share as u64, t + 1 == threads) {
                t += 1;
                used = 0;
            }
            let take = xf_part_take(
                j.len as u64,
                off as u64,
                share as u64,
                used as u64,
                t + 1 == threads,
            ) as usize;
            parts[t].push(Job {
                // SAFETY: `off + take <= j.len` (`xf_part_take_within_job`).
                ring: unsafe { j.ring.add(off) },
                host: unsafe { j.host.add(off) },
                len: take,
            });
            used += take;
            off += take;
        }
    }
    thread::scope(|s| {
        for part in parts.iter().filter(|p| !p.is_empty()) {
            let copy = &copy;
            s.spawn(move || part.iter().for_each(copy));
        }
    });
}

/// Copies below this use the plain copy.
pub(super) const STREAM_MIN_BYTES: usize = 16 * 1024;

/// `copy_nonoverlapping` for a destination that is not read again soon (a ring buffer the DMA
/// takes, a cache segment that waits for a later request): the bytes are written with
/// non-temporal stores, so the destination's lines are not first read into the cache. The C
/// library does the same above a size of several megabytes; the pieces of a K/V tile are
/// smaller than that, and measured on the Gaudi 2 host a plain copy of 256 KiB pieces ran at
/// two thirds of the rate of one large copy.
///
/// # Safety
/// As `std::ptr::copy_nonoverlapping`.
pub unsafe fn stream_copy(src: *const u8, dst: *mut u8, len: usize) {
    #[cfg(target_arch = "x86_64")]
    {
        if len >= STREAM_MIN_BYTES {
            use std::arch::x86_64::{
                __m128i, _mm_loadu_si128, _mm_prefetch, _mm_sfence, _mm_stream_si128, _MM_HINT_NTA,
            };
            // SAFETY: the caller's contract; every access below stays inside `len` bytes.
            unsafe {
                // bring the destination to a 64-byte line
                let head = (64 - (dst as usize & 63)) & 63;
                std::ptr::copy_nonoverlapping(src, dst, head);
                let (mut s, mut d) = (src.add(head), dst.add(head));
                let lines = (len - head) / 64;
                for _ in 0..lines {
                    _mm_prefetch(s.add(512) as *const i8, _MM_HINT_NTA);
                    let a = _mm_loadu_si128(s as *const __m128i);
                    let b = _mm_loadu_si128(s.add(16) as *const __m128i);
                    let c = _mm_loadu_si128(s.add(32) as *const __m128i);
                    let e = _mm_loadu_si128(s.add(48) as *const __m128i);
                    _mm_stream_si128(d as *mut __m128i, a);
                    _mm_stream_si128(d.add(16) as *mut __m128i, b);
                    _mm_stream_si128(d.add(32) as *mut __m128i, c);
                    _mm_stream_si128(d.add(48) as *mut __m128i, e);
                    s = s.add(64);
                    d = d.add(64);
                }
                _mm_sfence();
                let tail = len - head - lines * 64;
                std::ptr::copy_nonoverlapping(s, d, tail);
            }
            return;
        }
    }
    // SAFETY: the caller's contract.
    unsafe { std::ptr::copy_nonoverlapping(src, dst, len) }
}
