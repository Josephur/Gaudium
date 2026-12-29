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
use gaudium_base::threads::{self, JoinHandle};

use super::cores::CoreLink;
use super::layout as fw;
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
    /// The lane's rows the launch wrote, as scan requests the core takes ([`scan_parts`]).
    pub parts: Vec<ScanPart>,
    /// Rows of the lane no request can take (logged at the request's end).
    pub unscanned: u64,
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
    /// Rows no scan request could take ([`scan_parts`]).
    unscanned: u64,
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
        let builder = std::thread::Builder::new()
            .name("gdm-watchdog".into());
        let thread = threads::spawn_on(builder, move || run(setup, core, rx, launched))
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
            let _ = threads::wait(t);
        }
    }
}

fn run(setup: WatchdogSetup, core: Arc<Mutex<CoreLink>>, rx: Receiver<Job>, launched: Arc<AtomicU64>) {
    let mut counts: std::collections::BTreeMap<usize, Counts> = std::collections::BTreeMap::new();
    // whether the core takes work, as its link said when this thread last held it
    let mut dead = false;
    while let Ok(job) = gaudium_both::threads::recv(&rx) {
        let s = match job {
            Job::Begin(lane) => {
                counts.insert(lane, Counts::default());
                continue;
            }
            Job::End(lane) => {
                if let Some(n) = counts.remove(&lane) {
                    if n.unscanned > 0 {
                        eprintln!(
                            "[gaudium] circuit breaker (NIC core ARC 68), lane {lane}: {} rows of its steps were not scanned: each crosses the end of a 256 MiB window the core reads through",
                            n.unscanned
                        );
                    }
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
        n.unscanned += s.unscanned;
        if s.parts.is_empty() {
            continue;
        }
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
        // every request of the step; the first non-finite value is numbered among all the
        // step's scanned rows, in order
        let mut bad = 0u32;
        let mut first = None;
        let mut before = 0u32;
        let mut failed = false;
        for part in &s.parts {
            match setup.scan(&mut c, part.addr, &part.rows) {
                Ok((found, ack)) => {
                    n.core_ns += (f64::from(ack.value) / CORE_HZ * 1e9) as u64;
                    if first.is_none() {
                        first = found.first.map(|(r, e, b)| (before + r, e, b));
                    }
                    bad = bad.saturating_add(found.bad);
                    before += part.rows.len() as u32;
                }
                Err(_) => {
                    dead = !c.may_work();
                    failed = true;
                    break;
                }
            }
        }
        if failed {
            n.skipped += 1;
            continue;
        }
        let fresh = v::nc_fresh(s.launch, launched.load(Ordering::Acquire), s.ring);
        if fresh {
            n.scanned += 1;
            if bad > 0 {
                n.found += 1;
            }
        } else {
            n.skipped += 1;
        }
        b.scan(fresh, bad, first, s.step);
    }
}

/// One scan request of a step: the device address its rows are numbered from, and the rows.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ScanPart {
    pub addr: u64,
    pub rows: Vec<u32>,
}

/// The scan of rows `rows` of a step's buffer at `addr` (rows `stride` bytes apart, each
/// `row_bytes` long), split into requests the core takes: at most `MAX_ROWS` rows each, every
/// row numbered below `MAX_STEP_ROWS` from its request's address, and the bytes it reads inside
/// one 256 MiB window. A batched step whose lanes reach past row 64 is scanned in full this way
/// (#362). The second value: rows no request can take (a row that crosses a window's end); the
/// caller reports them.
pub fn scan_parts(addr: u64, stride: u64, row_bytes: u64, rows: &[u64]) -> (Vec<ScanPart>, u64) {
    // TODO(rusty-bends-overhaul): every listed row is scanned at addr + row * stride exactly once
    // or counted as unscanned; each part has 1..=MAX_ROWS rows, each below MAX_STEP_ROWS, and its
    // bytes lie in one window.
    let one_window = |a: u64, len: u64| len > 0 && len <= fw::WIN_SPAN && a % fw::WIN_SPAN <= fw::WIN_SPAN - len;
    let mut sorted = rows.to_vec();
    sorted.sort_unstable();
    sorted.dedup();
    let mut parts: Vec<ScanPart> = Vec::new();
    let mut base = 0u64;
    let mut unscanned = 0u64;
    for r in sorted {
        let fits = parts.last().is_some_and(|p| {
            let rel = r - base;
            (p.rows.len() as u64) < fw::MAX_ROWS && rel < fw::MAX_STEP_ROWS && one_window(p.addr, rel * stride + row_bytes)
        });
        if fits {
            parts.last_mut().unwrap().rows.push((r - base) as u32);
        } else if one_window(addr + r * stride, row_bytes) {
            base = r;
            parts.push(ScanPart { addr: addr + r * stride, rows: vec![0] });
        } else {
            unscanned += 1;
        }
    }
    (parts, unscanned)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// What the core accepts of one scan request (`wd_scan` in `firmware/nic-core/fw/main.c`).
    fn core_takes(p: &ScanPart, stride: u64, row_bytes: u64) -> bool {
        let top = u64::from(*p.rows.iter().max().unwrap());
        !p.rows.is_empty()
            && p.rows.len() as u64 <= fw::MAX_ROWS
            && p.rows.iter().all(|&r| u64::from(r) < fw::MAX_STEP_ROWS)
            && p.addr % 4 == 0
            && p.addr % fw::WIN_SPAN + top * stride + row_bytes <= fw::WIN_SPAN
    }

    /// The device address of every row the parts scan, in order.
    fn scanned(parts: &[ScanPart], stride: u64) -> Vec<u64> {
        parts.iter().flat_map(|p| p.rows.iter().map(move |&r| p.addr + u64::from(r) * stride)).collect()
    }

    #[test]
    fn every_row_of_a_wide_batched_step_is_scanned_in_requests_the_core_takes() {
        // 2048 hidden elements, rows 4 KiB apart; a buffer well inside one window
        let (addr, stride, row_bytes) = (0x1001_6000_0000_0000u64 + 0x40_0000, 4096, 4096);
        // lanes x (draft-k + 1) = 8 x 16 = 128 rows: every row of the step
        let all: Vec<u64> = (0..128).collect();
        // one lane's 16 rows at 112..128, which the old list skipped (past row 64)
        let lane: Vec<u64> = (112..128).collect();
        // a lane's accepted rows, out of order and not contiguous (a tree slot)
        let tree = vec![70, 66, 65, 64, 99];
        for rows in [all, lane, tree, vec![0], vec![63, 64]] {
            let (parts, unscanned) = scan_parts(addr, stride, row_bytes, &rows);
            assert_eq!(unscanned, 0, "{rows:?}");
            assert!(parts.iter().all(|p| core_takes(p, stride, row_bytes)), "{rows:?}: {parts:?}");
            let mut want: Vec<u64> = rows.iter().map(|r| addr + r * stride).collect();
            want.sort_unstable();
            assert_eq!(scanned(&parts, stride), want, "{rows:?}");
        }
        // 128 rows take four requests of 32; 64 rows of one lane in one window, two
        assert_eq!(scan_parts(addr, stride, row_bytes, &(0..128).collect::<Vec<_>>()).0.len(), 4);
        assert_eq!(scan_parts(addr, stride, row_bytes, &(0..64).collect::<Vec<_>>()).0.len(), 2);
        assert!(scan_parts(addr, stride, row_bytes, &[]).0.is_empty());
    }

    #[test]
    fn a_window_end_splits_the_requests_and_a_row_across_it_is_counted() {
        let (stride, row_bytes) = (4096u64, 4096u64);
        // rows 0..4 end exactly at a window's end, row 4 starts the next window
        let addr = 0x1001_6000_0000_0000u64 + fw::WIN_SPAN - 4 * stride;
        let (parts, unscanned) = scan_parts(addr, stride, row_bytes, &[0, 1, 2, 3, 4, 5]);
        assert_eq!(unscanned, 0);
        assert_eq!(parts.len(), 2);
        assert!(parts.iter().all(|p| core_takes(p, stride, row_bytes)));
        assert_eq!(scanned(&parts, stride).len(), 6);
        // a row that itself crosses the end cannot be read by any request
        let addr = 0x1001_6000_0000_0000u64 + fw::WIN_SPAN - stride - 2048;
        let (parts, unscanned) = scan_parts(addr, stride, row_bytes, &[0, 1, 2]);
        assert_eq!(unscanned, 1);
        assert!(parts.iter().all(|p| core_takes(p, stride, row_bytes)));
        assert_eq!(scanned(&parts, stride), vec![addr, addr + 2 * stride]);
    }
}
