//! The launch waterfall: one frame per launch the card ran, from the counters of the compute sync
//! manager's signal sets (`docs/flight-recorder.md`). The Web UI draws it; `GET
//! /gaudium/waterfall` and the event stream serve it.
//!
//! Two sources fill it, both opt-in:
//!
//! - `--flight-recorder-nic` (with `--nic-firmware`): NIC core ARC 47 samples three counters of
//!   each set about every 3 us and keeps one record per launch (`nic::recorder`).
//! - `--flight-recorder <file>`: the host recorder's thread, which reads the same counters over
//!   PCIe (a sample every ~0.2 ms), steps each set through the verified machine `fw_sm3_step` and
//!   frames a launch the same way. When the NIC core records, the host's frames are not added.
//!
//! A set's counters rise while a launch counts and go back to zero, one after another, when it
//! ends: the machine keeps each launch's highest counts and takes the first counter that goes
//! down as the start of the reset, so a sample taken in the middle of the zeroing does not count
//! as the launch's last progress (`fw_sm3_step`). Which frames a reader gets is the verified ring
//! cursor (`fw_wf_pending`, `fw_wf_oldest`, `fw_wf_drain_next`, `fr_rec_slot`).

use std::sync::Mutex;

use crate::decisions as v;

/// Frames the ring keeps.
pub const CAP: u64 = 256;
/// Signal sets followed.
pub const SETS: usize = 16;
/// MME signals per progress mark.
pub const MARK_STEP: u64 = 64;
pub const MARKS: usize = 16;

/// One launch, as one of the sources framed it. Times are nanoseconds on the source's clock.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Frame {
    /// Place in the ring (1-based), set when it is added.
    pub seq: u64,
    /// The source's own number of the frame (the NIC core's record number; 0 from the host).
    pub src_seq: u64,
    pub set: u32,
    pub t_start_ns: u64,
    pub t_last_ns: u64,
    pub t_reset_ns: u64,
    pub t_done_ns: u64,
    pub mme: u32,
    pub tpc: u32,
    pub edma: u32,
    pub samples: u32,
    /// The counters went to zero one after another (a sample saw the reset half done).
    pub race: bool,
    /// Time from the start to every `MARK_STEP` MME signals (0: not reached).
    pub marks_ns: [u64; MARKS],
    pub nic: bool,
}

/// What a reader is handed.
#[derive(Clone, Debug, PartialEq, Eq, Default)]
pub struct Snapshot {
    /// A source is running.
    pub active: bool,
    /// `"nic"`, `"host"` or `"off"`.
    pub source: &'static str,
    pub write_seq: u64,
    pub races: u64,
    /// Records the NIC core wrote that the host read too late (the core's ring had moved on).
    pub lost: u64,
    pub passes: u64,
    pub frames: Vec<Frame>,
}

struct Ring {
    slots: Vec<Option<Frame>>,
    write_seq: u64,
    read_seq: u64,
    races: u64,
    lost: u64,
    passes: u64,
    nic: bool,
    host: bool,
}

impl Ring {
    const fn new() -> Self {
        Self { slots: Vec::new(), write_seq: 0, read_seq: 0, races: 0, lost: 0, passes: 0, nic: false, host: false }
    }

    fn push(&mut self, mut f: Frame) {
        if self.slots.len() != CAP as usize {
            self.slots.resize_with(CAP as usize, || None);
        }
        self.write_seq += 1;
        f.seq = self.write_seq;
        self.races += u64::from(f.race);
        let slot = v::fr_rec_slot(self.write_seq - 1, CAP) as usize;
        self.slots[slot] = Some(f);
    }

    /// The frames after `since` that the ring still holds, oldest first.
    fn since(&self, since: u64) -> Vec<Frame> {
        let pending = v::fw_wf_pending(self.write_seq, since, CAP);
        if pending == 0 || self.slots.len() != CAP as usize {
            return Vec::new();
        }
        let start = v::fw_wf_oldest(self.write_seq, since, CAP);
        (0..pending)
            .filter_map(|k| {
                let seq = start + k + 1;
                self.slots[v::fr_rec_slot(seq - 1, CAP) as usize].clone().filter(|f| f.seq == seq)
            })
            .collect()
    }

    fn snapshot(&self, frames: Vec<Frame>) -> Snapshot {
        Snapshot {
            active: self.nic || self.host,
            source: if self.nic {
                "nic"
            } else if self.host {
                "host"
            } else {
                "off"
            },
            write_seq: self.write_seq,
            races: self.races,
            lost: self.lost,
            passes: self.passes,
            frames,
        }
    }
}

static RING: Mutex<Ring> = Mutex::new(Ring::new());

fn ring() -> std::sync::MutexGuard<'static, Ring> {
    RING.lock().unwrap_or_else(|e| e.into_inner())
}

/// A source starts (`nic`: the NIC core) or stops.
pub fn set_source(nic: bool, on: bool) {
    let mut r = ring();
    if nic {
        r.nic = on;
    } else {
        r.host = on;
    }
}

/// Does a source fill the waterfall now?
pub fn active() -> bool {
    let r = ring();
    r.nic || r.host
}

/// Adds frames for a test (as the NIC source).
#[cfg(any(test, feature = "test-support"))]
pub fn add_for_test(f: Frame) {
    set_source(true, true);
    add(vec![f], 1, 0);
}

/// Does the NIC core record now (the host's frames are then left out)?
pub fn nic_active() -> bool {
    ring().nic
}

/// Adds the frames of one source, with its pass count and the records it lost.
pub fn add(frames: Vec<Frame>, passes: u64, lost: u64) {
    let mut r = ring();
    r.passes = passes;
    r.lost += lost;
    for f in frames {
        r.push(f);
    }
}

/// The frames after `since` (for `GET /gaudium/waterfall?since=`).
pub fn snapshot(since: u64) -> Snapshot {
    let r = ring();
    let frames = r.since(since);
    r.snapshot(frames)
}

/// The frames no `drain` has handed out yet, for the event stream; advances the stream's cursor.
pub fn drain() -> Snapshot {
    let mut r = ring();
    let frames = r.since(r.read_seq);
    r.read_seq = v::fw_wf_drain_next(r.write_seq, r.read_seq, CAP, frames.len() as u64);
    r.snapshot(frames)
}

/// Has the ring frames the stream has not had?
pub fn pending() -> bool {
    let r = ring();
    v::fw_wf_pending(r.write_seq, r.read_seq, CAP) > 0
}

/// The host's machine per set: the verified `fw_sm3_step`, with the times and marks around it.
pub struct HostTracker {
    states: Vec<v::FwSm3State>,
    t_start: [u64; SETS],
    t_last: [u64; SETS],
    t_reset: [u64; SETS],
    samples: [u32; SETS],
    marks: [[u64; MARKS]; SETS],
    marks_done: [usize; SETS],
}

impl Default for HostTracker {
    fn default() -> Self {
        Self::new()
    }
}

impl HostTracker {
    pub fn new() -> Self {
        Self {
            states: vec![v::FwSm3State::FwSm3Idle; SETS],
            t_start: [0; SETS],
            t_last: [0; SETS],
            t_reset: [0; SETS],
            samples: [0; SETS],
            marks: [[0; MARKS]; SETS],
            marks_done: [0; SETS],
        }
    }

    fn mark(&mut self, s: usize, mme: u64, now: u64) {
        while self.marks_done[s] < MARKS && mme >= MARK_STEP * (self.marks_done[s] as u64 + 1) {
            self.marks[s][self.marks_done[s]] = now.saturating_sub(self.t_start[s]).max(1);
            self.marks_done[s] += 1;
        }
    }

    /// One sample of set `s` at `now` ns: the launch's frame when it ended with this sample.
    pub fn sample(&mut self, s: usize, mme: u64, tpc: u64, edma: u64, now: u64) -> Option<Frame> {
        let prev = self.states[s].clone();
        let out = v::fw_sm3_step(prev.clone(), mme, tpc, edma);
        let next = v::fw_out_next(out.clone());
        if v::fw_sm3_is_idle(prev.clone()) {
            if !v::fw_sm3_is_idle(next.clone()) {
                (self.t_start[s], self.t_last[s], self.t_reset[s], self.samples[s]) = (now, now, now, 1);
                self.marks[s] = [0; MARKS];
                self.marks_done[s] = 0;
                self.mark(s, mme, now);
            }
        } else {
            self.samples[s] = self.samples[s].saturating_add(1);
            if v::fw_sm3_is_active(prev.clone()) {
                if !v::fw_sm3_is_active(next.clone()) {
                    self.t_reset[s] = now;
                } else if v::fw_state_mme(next.clone()) > v::fw_state_mme(prev.clone())
                    || v::fw_state_tpc(next.clone()) > v::fw_state_tpc(prev.clone())
                    || v::fw_state_edma(next.clone()) > v::fw_state_edma(prev)
                {
                    self.t_last[s] = now;
                    self.mark(s, mme, now);
                }
            }
        }
        self.states[s] = next;
        v::fw_out_commit(out.clone()).then(|| Frame {
            seq: 0,
            src_seq: 0,
            set: s as u32,
            t_start_ns: self.t_start[s],
            t_last_ns: self.t_last[s],
            t_reset_ns: self.t_reset[s],
            t_done_ns: now,
            mme: v::fw_out_mme(out.clone()) as u32,
            tpc: v::fw_out_tpc(out.clone()) as u32,
            edma: v::fw_out_edma(out.clone()) as u32,
            samples: self.samples[s],
            race: v::fw_out_race(out),
            marks_ns: self.marks[s],
            nic: false,
        })
    }
}

/// The objects of the three counters of set `s` (its first MME, TPC and EDMA slot).
pub fn set_objects(s: usize) -> [u16; 3] {
    let base = 2048 + 128 * s as u16;
    [base, base + 16, base + 80]
}

#[cfg(test)]
mod tests {
    use super::*;

    fn frame(set: u32, race: bool) -> Frame {
        Frame { seq: 0, src_seq: 0, set, t_start_ns: 1, t_last_ns: 2, t_reset_ns: 3, t_done_ns: 4, mme: 5, tpc: 6, edma: 7, samples: 8, race, marks_ns: [0; MARKS], nic: false }
    }

    #[test]
    fn a_ring_hands_out_what_it_still_holds_oldest_first() {
        let mut r = Ring::new();
        for k in 0..(CAP + 10) {
            r.push(frame(k as u32 % 16, k % 3 == 0));
        }
        // the oldest ten were overwritten: a reader from 0 gets the newest CAP
        let got = r.since(0);
        assert_eq!(got.len(), CAP as usize);
        assert_eq!(got[0].seq, 11);
        assert_eq!(got.last().unwrap().seq, CAP + 10);
        assert!(got.windows(2).all(|w| w[1].seq == w[0].seq + 1));
        assert_eq!(r.since(CAP + 8).iter().map(|f| f.seq).collect::<Vec<_>>(), vec![CAP + 9, CAP + 10]);
        assert!(r.since(CAP + 10).is_empty());
        assert_eq!(r.races, (CAP + 10).div_ceil(3));
    }

    #[test]
    fn the_host_machine_frames_a_launch_and_holds_its_peak_through_the_reset() {
        let mut t = HostTracker::new();
        assert_eq!(t.sample(2, 0, 0, 0, 10), None);
        assert_eq!(t.sample(2, 10, 4, 1, 20), None);
        assert_eq!(t.sample(2, 130, 9, 2, 50), None);
        // the reset zeroes the MME counter first: no frame yet, the peak stays
        assert_eq!(t.sample(2, 0, 9, 2, 60), None);
        let f = t.sample(2, 0, 0, 0, 70).unwrap();
        assert_eq!((f.set, f.mme, f.tpc, f.edma, f.race), (2, 130, 9, 2, true));
        assert_eq!((f.t_start_ns, f.t_last_ns, f.t_reset_ns, f.t_done_ns, f.samples), (20, 50, 60, 70, 4));
        // two marks passed (64 and 128 MME signals), at the sample that passed them
        assert_eq!(&f.marks_ns[..3], &[30, 30, 0]);
        // a launch that resets all at once has no race
        assert_eq!(t.sample(5, 3, 3, 3, 100), None);
        let f = t.sample(5, 0, 0, 0, 110).unwrap();
        assert!(!f.race);
        assert_eq!(f.t_reset_ns, 110);
    }

    #[test]
    fn set_objects_are_the_first_slots_of_each_engine() {
        assert_eq!(set_objects(0), [2048, 2064, 2128]);
        assert_eq!(set_objects(15), [2048 + 1920, 2064 + 1920, 2128 + 1920]);
    }
}
