//! Raw DMA link rate measurement (`link_rates`) and standalone `--probe-copy` transfer
//! benchmark (`probe`).

use std::time::Instant;

use crate::hostmem::AnonMap;
use crate::synapse::device::HpuDevice;
use crate::synapse::ffi::SynapseError;
use crate::decisions::{
    hc_budget_fits, xf_probe_dev_off, xf_probe_host_need, xf_probe_span, xf_probe_span_fits,
    xf_slice_fits, xf_slice_off,
};

use super::copy::run_jobs;
use super::*;

impl XferRing {
    /// Raw link rates without a host copy: `(device to host, host to device)` bytes per second
    /// for `bytes` moved in commands of `cmd_bytes` between the ring and the first bytes of
    /// the device range `[dev_addr, dev_addr + dev_bytes)`, whose content is read and written
    /// back unchanged. A round that would reach past that range is refused. Every command
    /// this queues is complete, or has failed, when it returns, also on an error.
    pub fn link_rates(
        &mut self,
        dev: &HpuDevice,
        dev_addr: u64,
        dev_bytes: u64,
        bytes: u64,
        cmd_bytes: usize,
    ) -> Result<(u64, u64), SynapseError> {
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
            self.link_rates_on(&link, dev_addr, dev_bytes, bytes, cmd_bytes)
        }));
        let res = match run_res {
            Ok(r) => r,
            Err(panic) => {
                let sync_res = dev.sync_all();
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

    /// [`Self::link_rates`] over any [`Link`].
    pub(super) fn link_rates_on<L: Link>(
        &self,
        link: &L,
        dev_addr: u64,
        dev_bytes: u64,
        bytes: u64,
        cmd_bytes: usize,
    ) -> Result<(u64, u64), SynapseError> {
        let cmd = cmd_bytes.clamp(4096, self.buf_bytes) as u64;
        let buf = self.buf_bytes as u64;
        // the commands of this size that lie inside one ring buffer (`xf_slice_fits`)
        let per_buf = (0u64..).take_while(|&k| xf_slice_fits(k, cmd, buf)).count() as u64;
        let n = self.bufs.len() as u64;
        let span = xf_probe_span(n, per_buf, cmd);
        if !xf_probe_span_fits(n, per_buf, cmd, dev_bytes) {
            return Err(SynapseError::Guard(format!(
                "link probe: a round of {span} bytes reaches past the {dev_bytes} device bytes it was given"
            )));
        }
        let rounds = bytes.div_ceil(span.max(1)).max(1);
        let mut rates = [0u64; 2];
        for (dir, rate) in rates.iter_mut().enumerate() {
            let to_host = dir == 0;
            let t0 = Instant::now();
            for _ in 0..rounds {
                then_drained(
                    || {
                        for b in 0..n {
                            let base = self.bufs[b as usize].ptr();
                            for k in 0..per_buf {
                                let at = dev_addr + xf_probe_dev_off(b, per_buf, k, cmd);
                                // SAFETY: slice `k` lies inside ring buffer `b`
                                // (`xf_slice_fits`), and the command inside the round's span
                                // on the device (`xf_probe_cmd_within_span`), which lies
                                // inside the caller's range (checked above).
                                unsafe {
                                    let host = base.add(xf_slice_off(k, cmd) as usize);
                                    if to_host {
                                        link.enqueue_d2h(at, cmd, host)?;
                                    } else {
                                        link.enqueue_h2d(host, cmd, at)?;
                                    }
                                }
                            }
                        }
                        Ok(())
                    },
                    || link.drain(to_host),
                )?;
            }
            let s = t0.elapsed().as_secs_f64().max(1e-9);
            *rate = ((rounds * span) as f64 / s) as u64;
        }
        Ok((rates[0], rates[1]))
    }
}

/// Whether the probe may take its host memory: the ordinary memory it holds at its peak
/// (`xf_probe_host_need`: a buffer of `device_bytes`, or the two buffers of `copy_bytes` of the
/// host-copy test) and the `ring_bytes` pinned beside it must fit in what the host and the
/// control groups of this process have left (`hc_budget_fits`). The pages of a mapping exist
/// only once a copy writes them, so a probe that does not fit would be stopped by the kernel
/// in the middle of transfers, not by a failed allocation; an error here says what is missing
/// before anything is allocated.
pub(super) fn probe_admission(
    device_bytes: u64,
    copy_bytes: u64,
    ring_bytes: u64,
    mem: &crate::hostmem::HostMemory,
) -> Result<(), String> {
    let need = xf_probe_host_need(device_bytes, copy_bytes);
    let available = mem.available();
    if hc_budget_fits(need, ring_bytes, available) {
        return Ok(());
    }
    let g = |b: u64| b as f64 / (1u64 << 30) as f64;
    Err(format!(
        "the copy probe needs {:.2} GiB of host memory ({:.2} GiB of buffers and {:.2} GiB of pinned transfer buffers), and {:.2} GiB are available ({}). Give it fewer GiB, or free host memory",
        g(need.saturating_add(ring_bytes)),
        g(need),
        g(ring_bytes),
        g(available),
        mem.describe()
    ))
}

/// Measures the copies of this machine and card and prints them: the raw link in both
/// directions for two kinds of pinned memory and several command sizes, the host copy alone,
/// and whole copies through the ring. `gib`: device bytes used, in GiB.
pub fn probe(gib: u64) -> Result<(), String> {
    use crate::decisions::HbmCat;
    let gib = gib.clamp(1, 16);
    let bytes = gib << 30;
    // the host-copy test at the end: two buffers of this size
    let copy_bytes = (1u64 << 30).min(bytes);
    // host memory first: nothing is allocated, and no card is opened, for a probe that would
    // not fit
    let mem = crate::hostmem::HostMemory::read();
    probe_admission(
        bytes,
        copy_bytes,
        XferRing::planned_bytes(RING_BUFS, RING_BUF_BYTES),
        &mem,
    )?;
    let api = Arc::new(SynapseApi::load_default().map_err(|e| format!("load libSynapse.so: {e}"))?);
    let mut dev =
        HpuDevice::open_gaudi2(Arc::clone(&api)).map_err(|e| format!("open Gaudi 2: {e}"))?;
    let addr = dev
        .dmalloc(bytes, HbmCat::CatScratch, "copy_probe")
        .map_err(|e| format!("allocate {gib} GiB of device memory: {e}"))?;
    dev.seal_with_shared_workspace(0)
        .map_err(|e| format!("seal: {e}"))?;
    dev.zero_hbm_compute(addr, bytes)
        .map_err(|e| format!("zero device memory: {e}"))?;
    // SAFETY: the stream belongs to `dev`.
    unsafe { dev.sync_stream(dev.compute_stream()) }.map_err(|e| format!("sync: {e}"))?;
    let g = |b: u64| b as f64 / (1u64 << 30) as f64;
    println!(
        "copy probe: {gib} GiB of device memory; host: {}; {} logical CPUs",
        mem.describe(),
        thread::available_parallelism().map_or(0, |n| n.get())
    );

    for kind in [RingKind::MappedHuge, RingKind::Malloc] {
        let t0 = Instant::now();
        let leave = crate::hostmem::HostMemory::read().admit(
            "the probe's pinned transfer ring",
            XferRing::planned_bytes(RING_BUFS, RING_BUF_BYTES),
        )?;
        let mut ring = XferRing::new(&dev, RING_BUFS, RING_BUF_BYTES, kind, 4, leave)
            .map_err(|e| format!("ring {kind:?}: {e}"))?;
        println!(
            "ring {kind:?}: {} x {} MiB pinned in {:.1} ms",
            RING_BUFS,
            RING_BUF_BYTES >> 20,
            t0.elapsed().as_secs_f64() * 1e3
        );
        for cmd in [256usize << 10, 2 << 20, 8 << 20, 64 << 20] {
            let (d2h, h2d) = ring
                .link_rates(&dev, addr, bytes, bytes.min(2 << 30), cmd)
                .map_err(|e| format!("link rates: {e}"))?;
            println!(
                "  link, commands of {:>6} KiB: device to host {:.2} GiB/s, host to device {:.2} GiB/s",
                cmd >> 10,
                g(d2h),
                g(h2d)
            );
        }
        // whole copies through the ring: into fresh host memory, out of it again, and into
        // memory that was already written
        for threads in [1usize, 2, 4, 6, 8] {
            ring.set_threads(threads);
            let mut leave = crate::hostmem::HostMemory::read()
                .admit("the probe's host buffer", AnonMap::mapped_len(bytes))?;
            let mut host = AnonMap::new(bytes, &mut leave)?;
            for piece_bytes in [256u64 << 10, 32 << 20] {
                // the pieces of this size that lie inside the device bytes and inside `host`
                let pieces: Vec<Piece> = (0u64..)
                    .take_while(|&i| xf_slice_fits(i, piece_bytes, bytes))
                    .map(|i| {
                        let off = xf_slice_off(i, piece_bytes);
                        Piece {
                            dev: addr + off,
                            // SAFETY: inside `host`, a mapping of `bytes` (`xf_slice_fits`).
                            host: unsafe { host.as_mut_ptr().add(off as usize) },
                            len: piece_bytes as usize,
                        }
                    })
                    .collect();
                // SAFETY: the pieces tile `host` and the probe's device allocation.
                let (_, save) = unsafe { ring.d2h(&dev, &pieces, &mut || false) }
                    .map_err(|e| format!("d2h: {e}"))?;
                let restore =
                    unsafe { ring.h2d(&dev, &pieces) }.map_err(|e| format!("h2d: {e}"))?;
                println!(
                    "  {threads} copy thread(s), pieces of {:>6} KiB: to host {:.2} GiB/s ({} commands, copy {:.0} ms, link wait {:.0} ms of {:.0} ms); to device {:.2} GiB/s (copy {:.0} ms, link wait {:.0} ms of {:.0} ms)",
                    piece_bytes >> 10,
                    g(save.rate()),
                    save.commands,
                    save.copy_s * 1e3,
                    save.wait_s * 1e3,
                    save.wall_s * 1e3,
                    g(restore.rate()),
                    restore.copy_s * 1e3,
                    restore.wait_s * 1e3,
                    restore.wall_s * 1e3,
                );
            }
        }
    }
    // the host copy alone, between two anonymous mappings
    let n = copy_bytes as usize;
    let admit = || {
        crate::hostmem::HostMemory::read().admit(
            "a buffer of the probe's host-copy test",
            AnonMap::mapped_len(n as u64),
        )
    };
    let mut a = AnonMap::new(n as u64, &mut admit()?)?;
    // written before the next buffer is asked for: that asking counts it
    a.as_mut_slice().fill(1);
    for threads in [1usize, 2, 4, 6, 8] {
        let mut b = AnonMap::new(n as u64, &mut admit()?)?;
        let job = [Job {
            ring: a.as_mut_ptr(),
            host: b.as_mut_ptr(),
            len: n,
        }];
        let t0 = Instant::now();
        // SAFETY: two live mappings of `n` bytes.
        unsafe { run_jobs(&job, threads, true) };
        let fresh = t0.elapsed().as_secs_f64();
        let t1 = Instant::now();
        unsafe { run_jobs(&job, threads, true) };
        let warm = t1.elapsed().as_secs_f64();
        println!(
            "host copy of 1 GiB on {threads} thread(s): {:.2} GiB/s into fresh memory, {:.2} GiB/s into written memory",
            g((n as f64 / fresh) as u64),
            g((n as f64 / warm) as u64)
        );
    }
    Ok(())
}
