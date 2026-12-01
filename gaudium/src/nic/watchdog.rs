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

/// One decode step's report.
#[derive(Debug, Clone)]
pub struct StepJob {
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
    Begin(Option<Arc<Breaker>>),
    Step(StepJob),
    End,
    Quit,
}

/// What the watchdog did in the request now going on (reported at its end; decides nothing).
#[derive(Debug, Default)]
pub struct Counts {
    pub scanned: AtomicU64,
    pub skipped: AtomicU64,
    pub found: AtomicU64,
    pub core_ns: AtomicU64,
}

/// The watchdog of an engine: its thread and its counts.
pub struct Watchdog {
    tx: Sender<Job>,
    thread: Option<JoinHandle<()>>,
    pub counts: Arc<Counts>,
}

impl Watchdog {
    pub fn start(setup: WatchdogSetup, core: Arc<Mutex<CoreLink>>, launched: Arc<AtomicU64>) -> Result<Self, String> {
        let (tx, rx) = channel();
        let counts = Arc::new(Counts::default());
        let c2 = Arc::clone(&counts);
        let thread = std::thread::Builder::new()
            .name("gdm-watchdog".into())
            .spawn(move || run(setup, core, rx, launched, c2))
            .map_err(|e| format!("start the watchdog thread: {e}"))?;
        Ok(Self { tx, thread: Some(thread), counts })
    }

    /// A request begins (`None`: a request no breaker watches).
    pub fn begin(&self, breaker: Option<Arc<Breaker>>) {
        let _ = self.tx.send(Job::Begin(breaker));
    }

    pub fn step(&self, job: StepJob) {
        let _ = self.tx.send(Job::Step(job));
    }

    /// The request ended: the thread logs what it did once it has caught up.
    pub fn end(&self) {
        let _ = self.tx.send(Job::End);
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

fn run(setup: WatchdogSetup, core: Arc<Mutex<CoreLink>>, rx: Receiver<Job>, launched: Arc<AtomicU64>, counts: Arc<Counts>) {
    let mut breaker: Option<Arc<Breaker>> = None;
    // whether the core takes work, as its link said when this thread last held it
    let mut dead = false;
    while let Ok(job) = rx.recv() {
        let s = match job {
            Job::Begin(b) => {
                breaker = b;
                for c in [&counts.scanned, &counts.skipped, &counts.found, &counts.core_ns] {
                    c.store(0, Ordering::Relaxed);
                }
                continue;
            }
            Job::End => {
                if breaker.take().is_some() {
                    let n = counts.scanned.load(Ordering::Relaxed);
                    eprintln!(
                        "[gaudium] circuit breaker (NIC core ARC 68): {n} steps scanned, {} skipped (their buffer was rewritten first), {} with a non-finite value; {:.1} us of core time per step",
                        counts.skipped.load(Ordering::Relaxed),
                        counts.found.load(Ordering::Relaxed),
                        counts.core_ns.load(Ordering::Relaxed) as f64 / 1e3 / n.max(1) as f64
                    );
                }
                continue;
            }
            Job::Quit => return,
            Job::Step(s) => s,
        };
        let Some(b) = breaker.as_ref() else { continue };
        if b.ended() {
            continue;
        }
        // a step whose buffer's next writer is already launched is not worth the core's time
        if dead || !v::nc_fresh(s.launch, launched.load(Ordering::Acquire), s.ring) {
            counts.skipped.fetch_add(1, Ordering::Relaxed);
            continue;
        }
        let Ok(mut c) = core.lock() else { return };
        // a verified core that has not accepted the configuration yet is given it once
        if c.usable() && !c.may_work() {
            let _ = setup.configure(&mut c);
        }
        dead = !c.may_work();
        if dead {
            counts.skipped.fetch_add(1, Ordering::Relaxed);
            continue;
        }
        match setup.scan(&mut c, s.addr, &s.rows) {
            Ok((found, ack)) => {
                let fresh = v::nc_fresh(s.launch, launched.load(Ordering::Acquire), s.ring);
                counts.core_ns.fetch_add((f64::from(ack.value) / CORE_HZ * 1e9) as u64, Ordering::Relaxed);
                if fresh {
                    counts.scanned.fetch_add(1, Ordering::Relaxed);
                    if found.bad > 0 {
                        counts.found.fetch_add(1, Ordering::Relaxed);
                    }
                } else {
                    counts.skipped.fetch_add(1, Ordering::Relaxed);
                }
                b.scan(fresh, found.bad, found.first, s.step);
            }
            Err(_) => dead = !c.may_work(),
        }
    }
}
