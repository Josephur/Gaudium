//! The flight recorder on a NIC core (`--flight-recorder-nic`, with `--nic-firmware`): the core
//! with ARC number 47 follows three counters of each of the 16 signal sets of the compute sync
//! manager about every 3 us, and keeps one record per launch (start, last progress, reset, the
//! highest counts and a time stamp every 64 MME signals). A host thread asks for the new records
//! every few milliseconds and adds them to the launch waterfall (`synapse::waterfall`).
//!
//! The core only reads the counters (the firmware's one uncached load, `sm3_count`); it writes no
//! sync object and touches no device memory. The host thread talks to it only through the
//! mailbox of the #174 core link, and stops before the device closes (`NicCores::stop`).

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::thread::JoinHandle;
use std::time::Duration;

use super::cores::CoreLink;
use super::layout as fw;
use super::selftest::CORE_HZ;
use super::wire::{fr_read, fr_start, FrRecord};
use crate::synapse::waterfall::{self, Frame};

/// Time between two reads of the core's new records.
const POLL: Duration = Duration::from_millis(5);

/// A record of the core as a waterfall frame (core cycles to nanoseconds from the launch's start
/// on the core's clock).
pub fn frame_of(r: &FrRecord) -> Frame {
    let ns = |cycles: u32| (f64::from(cycles) * 1e9 / CORE_HZ) as u64;
    let mut marks_ns = [0u64; waterfall::MARKS];
    for (k, m) in r.marks.iter().enumerate().take(waterfall::MARKS) {
        marks_ns[k] = ns(*m);
    }
    Frame {
        seq: 0,
        src_seq: u64::from(r.seq),
        set: r.set,
        t_start_ns: ns(r.t_start),
        t_last_ns: ns(r.t_last),
        t_reset_ns: ns(r.t_reset),
        t_done_ns: ns(r.t_done),
        mme: r.mme,
        tpc: r.tpc,
        edma: r.edma,
        samples: r.samples,
        race: r.flags & 1 != 0,
        marks_ns,
        nic: true,
    }
}

/// The host side of the recorder: its thread, stopped before the device closes.
pub struct RecorderThread {
    stop: Arc<AtomicBool>,
    thread: Mutex<Option<JoinHandle<()>>>,
}

impl RecorderThread {
    /// Starts the core's recording and the thread that reads it; `None` (logged) when the core
    /// refuses.
    pub fn start(core: Arc<Mutex<CoreLink>>) -> Option<Self> {
        {
            let Ok(mut c) = core.lock() else { return None };
            if let Err(e) = fr_start(&mut c) {
                eprintln!("[gaudium] {}: off, the recorder's core refused to start: {e}", super::options::RECORDER_FLAG);
                return None;
            }
        }
        waterfall::set_source(true, true);
        let stop = Arc::new(AtomicBool::new(false));
        let s2 = Arc::clone(&stop);
        let thread = std::thread::Builder::new()
            .name("gdm-nic-recorder".into())
            .spawn(move || run(core, s2))
            .map_err(|e| eprintln!("[gaudium] {}: no thread: {e}", super::options::RECORDER_FLAG))
            .ok()?;
        eprintln!(
            "[gaudium] flight recorder on NIC core ARC {} ({}): one record per launch from the counters of sync manager 3, about every 3 us",
            fw::ARC_RECORDER,
            super::options::RECORDER_FLAG
        );
        Some(Self { stop, thread: Mutex::new(Some(thread)) })
    }

    /// Stops the thread (it reads what is left first) and waits for it.
    pub fn stop(&self) {
        self.stop.store(true, Ordering::Release);
        if let Some(t) = self.thread.lock().unwrap_or_else(|e| e.into_inner()).take() {
            let _ = t.join();
        }
        waterfall::set_source(true, false);
    }
}

fn run(core: Arc<Mutex<CoreLink>>, stop: Arc<AtomicBool>) {
    // the next record wanted, and the records the core had overwritten before they were read
    let (mut want, mut lost_total) = (1u32, 0u64);
    let (mut frames_total, mut races, mut passes) = (0u64, 0u64, 0u32);
    loop {
        let last = stop.load(Ordering::Acquire);
        loop {
            let Ok(mut c) = core.lock() else { return };
            if !c.may_work() {
                eprintln!("[gaudium] {}: the recorder's core is out of use; the waterfall stops", super::options::RECORDER_FLAG);
                waterfall::set_source(true, false);
                return;
            }
            let Ok(read) = fr_read(&mut c, want) else { break };
            drop(c);
            let lost = u64::from(read.first.saturating_sub(want));
            lost_total += lost;
            let n = read.records.len() as u64;
            if let Some(r) = read.records.last() {
                want = r.seq + 1;
            }
            frames_total += n;
            races += read.records.iter().filter(|r| r.flags & 1 != 0).count() as u64;
            passes = read.passes;
            waterfall::add(read.records.iter().map(frame_of).collect(), u64::from(read.passes), lost);
            // a full read: more may be waiting
            if n < fw::FR_READ_MAX {
                break;
            }
        }
        if last {
            eprintln!(
                "[gaudium] flight recorder (NIC core ARC {}): {frames_total} launches recorded ({races} with a staggered reset), {lost_total} overwritten on the core before the host read them, {passes} sampling passes",
                fw::ARC_RECORDER
            );
            return;
        }
        std::thread::sleep(POLL);
    }
}
