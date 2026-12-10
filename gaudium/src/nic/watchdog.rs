//! The circuit breaker's watchdog on a NIC core (`--circuit-breaker-nic`): after each decode
//! step the engine reports, the core with ARC number 68 scans the step's rows of the hidden state
//! the head reads (the last layer's output) for NaNs and infinities, beside the decode loop. A
//! fresh answer that found one ends the request through its breaker (`cb_scan_event`).
//!
//! The decode loop never waits for the core: a report is one channel send. A step whose buffer a
//! later launch may already be writing is not scanned (`nc_fresh`), nor is an answer used that
//! the core finished after such a launch: what it read may be a later step's. When the core is
//! slower than the decode loop, the steps in between are counted as skipped, and the breaker
//! sees the newest step it could scan. Whether the core takes work is its session's
//! (`nc_may_work`), as for the other features on the NIC cores.

use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::mpsc::{channel, Receiver, Sender};
use std::sync::{Arc, Mutex};
use std::thread::JoinHandle;

use super::cores::CoreLink;
use super::selftest::CORE_HZ;
use super::wire::WatchdogSetup;
use crate::circuit_breaker::Breaker;
use crate::verified as v;

/// One decode step's report, for one lane.
#[derive(Clone)]
pub struct StepJob {
    /// The lane whose rows these are, and the breaker of the request it serves: a value the
    /// core finds ends that request, and no other.
    pub lane: usize,
    pub breaker: Arc<Breaker>,
    /// The step's launch number and the ring of buffers its loop writes in turn (`nc_fresh`).
    pub launch: u64,
    pub ring: u64,
    /// The step's number in its request.
    pub step: u64,
    /// The rows the launch wrote, and which of them to scan.
    pub addr: u64,
    pub rows: Vec<u32>,
}

enum Job {
    /// A request watched by a breaker begins on a lane.
    Begin(usize),
    Step(StepJob),
    /// The request of a lane ended: the thread logs what it did once it has caught up.
    End(usize),
    Quit,
}

/// What the watchdog did in a lane's request (logged at its end; decides nothing).
#[derive(Debug, Default, Clone, Copy)]
struct Counts {
    scanned: u64,
    skipped: u64,
    found: u64,
    core_ns: u64,
}

/// The watchdog of an engine: its thread.
pub struct Watchdog {
    tx: Sender<Job>,
    thread: Option<JoinHandle<()>>,
}

impl Watchdog {
    pub fn start(setup: WatchdogSetup, core: Arc<Mutex<CoreLink>>, launched: Arc<AtomicU64>) -> Result<Self, String> {
        super::cores::configure_at_start(&core, "the circuit breaker's NaN scan", |c| setup.configure(c))?;
        let (tx, rx) = channel();
        let thread = std::thread::Builder::new()
            .name("gdm-watchdog".into())
            .spawn(move || run(setup, core, rx, launched))
            .map_err(|e| format!("start the watchdog thread: {e}"))?;
        Ok(Self { tx, thread: Some(thread) })
    }

    /// A request a breaker watches begins on `lane`.
    pub fn begin(&self, lane: usize) {
        let _ = self.tx.send(Job::Begin(lane));
    }

    pub fn step(&self, job: StepJob) {
        let _ = self.tx.send(Job::Step(job));
    }

    /// The request of `lane` ended.
    pub fn end(&self, lane: usize) {
        let _ = self.tx.send(Job::End(lane));
    }
}

impl Drop for Watchdog {
    fn drop(&mut self) {
        let _ = self.tx.send(Job::Quit);
        if let Some(t) = self.thread.take() {
            let _ = t.join();
        }
    }
}

fn run(setup: WatchdogSetup, core: Arc<Mutex<CoreLink>>, rx: Receiver<Job>, launched: Arc<AtomicU64>) {
    let mut counts: std::collections::BTreeMap<usize, Counts> = std::collections::BTreeMap::new();
    // whether the core takes work, as its link said when this thread last held it
    let mut dead = false;
    while let Ok(job) = rx.recv() {
        let s = match job {
            Job::Begin(lane) => {
                counts.insert(lane, Counts::default());
                continue;
            }
            Job::End(lane) => {
                if let Some(n) = counts.remove(&lane) {
                    eprintln!(
                        "[gaudium] circuit breaker (NIC core ARC 68), lane {lane}: {} steps scanned, {} skipped (their buffer was rewritten first), {} with a non-finite value; {:.1} us of core time per step",
                        n.scanned,
                        n.skipped,
                        n.found,
                        n.core_ns as f64 / 1e3 / n.scanned.max(1) as f64
                    );
                }
                continue;
            }
            Job::Quit => return,
            Job::Step(s) => s,
        };
        let b = &s.breaker;
        if b.ended() {
            continue;
        }
        let n = counts.entry(s.lane).or_default();
        // a step whose buffer's next writer is already launched is not worth the core's time
        if dead || !v::nc_fresh(s.launch, launched.load(Ordering::Acquire), s.ring) {
            n.skipped += 1;
            continue;
        }
        let Ok(mut c) = core.lock() else { return };
        // a core verified anew since the watchdog started is given its configuration again
        super::cores::configure_again(&mut c, "the circuit breaker's NaN scan", |c| setup.configure(c));
        dead = !c.may_work();
        if dead {
            n.skipped += 1;
            continue;
        }
        match setup.scan(&mut c, s.addr, &s.rows) {
            Ok((found, ack)) => {
                let fresh = v::nc_fresh(s.launch, launched.load(Ordering::Acquire), s.ring);
                n.core_ns += (f64::from(ack.value) / CORE_HZ * 1e9) as u64;
                if fresh {
                    n.scanned += 1;
                    if found.bad > 0 {
                        n.found += 1;
                    }
                } else {
                    n.skipped += 1;
                }
                b.scan(fresh, found.bad, found.first, s.step);
            }
            Err(_) => dead = !c.may_work(),
        }
    }
}
