//! The prefill/decode slice driver every lane engine shares.
//!
//! A request enters a free lane without running its prompt. From then on every pass of a lane
//! loop gives the card to one piece of work, as [`LaneSched`] (the verified `lt_turn`) says: one
//! prefill slice of one lane, or one decode step of every decoding lane. A decoding lane so
//! keeps stepping while another lane's long prompt is prefilled, and two prompts share the card
//! slice by slice.
//!
//! A family supplies its resumable prefill through [`SlicedLanes`]: one slice runs the lane's
//! next prompt tile, and the slice of the prompt's last tile also reads out its last row (the
//! tile, the readout, the first token and the first speculative block share scratch buffers no
//! other lane may touch in between). The family's own lane loop keeps its admission and its
//! decode steps; it asks [`SliceDriver`] whose turn it is and hands prefill turns to it.

use std::time::Instant;

use crate::core::lanes::{LaneSched, LaneTable};
use crate::verified::LaneTurn;

/// How a prefill slice left its lane.
pub(crate) enum Slice<R> {
    /// Tiles are left. The one just launched may still be in flight.
    More,
    /// The prompt is in and its last row read out, or the request was cancelled: what finishing
    /// the lane needs. Nothing is in flight.
    Ready(R),
}

/// A family's lanes, as the slice driver drives them.
pub(crate) trait SlicedLanes {
    /// A request whose prompt is being prefilled (its lane is in the prefill state).
    type Pre;
    /// What the last slice hands [`SlicedLanes::finish_prefill`].
    type Ready;
    /// A decoding request.
    type Run;

    fn lane_table(&self) -> &LaneTable;
    fn lane_table_mut(&mut self) -> &mut LaneTable;
    /// Prompt tiles of `pre` not launched yet.
    fn tiles_left(pre: &Self::Pre) -> u64;
    /// Lane `lane`'s next slice: its next tile, and after the prompt's last tile the readout of
    /// its last row. A request cancelled since the slice before runs no tile.
    fn prefill_slice(&mut self, lane: usize, pre: &mut Self::Pre) -> Result<Slice<Self::Ready>, String>;
    /// After lane `lane`'s last slice: its first token (and first speculative block). `Ok(None)`:
    /// the request already ended (its `Done` is sent).
    fn finish_prefill(
        &mut self,
        lane: usize,
        pre: Self::Pre,
        ready: Self::Ready,
    ) -> Result<Option<Self::Run>, String>;
    /// Lane `lane`'s slice failed with `err` (the engine drained its streams): the request ends
    /// with it. `Ok(None)` when it did; `Err` ends the lane loop (a failed drain).
    fn fail_prefill(&mut self, lane: usize, pre: Self::Pre, err: String) -> Result<Option<Self::Run>, String>;
    /// Does lane `lane`'s prompt wait for work beside the card (an image the host encodes)? It then
    /// has no turn, and the other lanes have theirs.
    fn waits(&mut self, _lane: usize) -> bool {
        false
    }
    /// Drains the prefill tile in flight (before other work touches the card).
    fn drain_prefill(&mut self) -> Result<(), String>;
    /// Has `run` ended (its lane drains without decoding)?
    fn run_done(run: &Self::Run) -> bool;
}

/// Whose turn the next pass is.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Turn {
    /// Nothing to do on the card.
    Idle,
    /// One prefill slice of this lane ([`SliceDriver::prefill`]).
    Prefill(usize),
    /// One decode step of every decoding lane (then [`SliceDriver::step_ended`]).
    Decode,
}

/// Microseconds since `t0` (the lane schedule's time unit).
pub(crate) fn micros_since(t0: Instant) -> u64 {
    #[cfg(test)]
    if let Some(told) = TOLD.get() {
        return told;
    }
    u64::try_from(t0.elapsed().as_micros()).unwrap_or(u64::MAX)
}

#[cfg(test)]
thread_local! {
    /// What every slice and step of this thread takes, whatever the clock says: that of a test's card.
    pub(crate) static TOLD: std::cell::Cell<Option<u64>> = const { std::cell::Cell::new(None) };
}

/// The prefilling lanes that wait for nothing beside the card.
fn reading<'a, E: SlicedLanes>(eng: &'a mut E, pre: &'a [Option<E::Pre>]) -> impl Iterator<Item = (usize, &'a E::Pre)> {
    pre.iter().enumerate().filter_map(|(l, p)| p.as_ref().map(|p| (l, p))).filter(|&(l, _)| !eng.waits(l))
}

/// Is any lane prefilling?
pub(crate) fn any_prefilling<P>(pre: &[Option<P>]) -> bool {
    pre.iter().any(Option::is_some)
}

/// The slice schedule of one lane loop and the prefill tile it has in flight.
pub(crate) struct SliceDriver {
    sched: LaneSched,
    /// When the slice whose tile is in flight began.
    slice_t0: Option<Instant>,
}

impl SliceDriver {
    /// The driver of `n` lanes: nothing owed, nothing in flight.
    pub(crate) fn new(n: usize) -> Self {
        Self {
            sched: LaneSched::new(n),
            slice_t0: None,
        }
    }

    /// A request entered lane `lane` (its prompt runs slice by slice from the next pass on).
    pub(crate) fn admitted(&mut self, lane: usize) {
        self.sched.admitted(lane);
    }

    /// Drains the prefill tile in flight unless the next piece of work is the next tile of its
    /// own lane (`next`), and charges the slice's time to the schedule. `next = None` before a new
    /// request touches the card.
    pub(crate) fn settle<E: SlicedLanes>(
        &mut self,
        eng: &mut E,
        next: Option<usize>,
        pre: &[Option<E::Pre>],
    ) -> Result<(), String> {
        if !self.sched.must_drain(next) {
            return Ok(());
        }
        eng.drain_prefill()?;
        let us = self.slice_t0.take().map_or(0, micros_since);
        let decoding = eng.lane_table().batch().len() as u64;
        let prefilling = reading(eng, pre).count() as u64;
        self.sched.slice_drained(us, decoding, prefilling);
        Ok(())
    }

    /// This pass's turn (`decoding`: a lane decodes; `ahead`: a decode step is queued ahead). It is
    /// idle too while every prompt left waits for work beside the card.
    /// A tile in flight is drained now unless the turn is the next tile of its own lane
    /// (draining only raises the decode time owed from its floor, so the turn stands).
    pub(crate) fn turn<E: SlicedLanes>(
        &mut self,
        eng: &mut E,
        pre: &[Option<E::Pre>],
        decoding: bool,
        ahead: bool,
    ) -> Result<Turn, String> {
        // TODO(rusty-bends-overhaul): a lane that waits gets no turn, and one that does not is never
        // passed over for it.
        let next = self.sched.next_prefill(reading(eng, pre).map(|(l, p)| (l, E::tiles_left(p))));
        let turn = self.sched.turn(next.is_some(), decoding, ahead);
        let own_tile = match turn {
            LaneTurn::LtPrefill => next,
            LaneTurn::LtDecode | LaneTurn::LtIdle => None,
        };
        self.settle(eng, own_tile, pre)?;
        Ok(match turn {
            LaneTurn::LtIdle => Turn::Idle,
            LaneTurn::LtPrefill => {
                Turn::Prefill(next.ok_or("internal: a prefill turn with no prefilling lane")?)
            }
            LaneTurn::LtDecode => Turn::Decode,
        })
    }

    /// The decoding lanes ran a step that began at `t0`.
    pub(crate) fn step_ended(&mut self, t0: Instant) {
        self.sched.step_ended(micros_since(t0));
    }

    /// One prefill slice of lane `lane`: its next tile, and after the prompt's last tile its
    /// first token (the lane decodes from then on, or drains when its request already ended).
    /// `Ok(true)`: the lane left its prefill state (the caller publishes the lanes' view).
    pub(crate) fn prefill<E: SlicedLanes>(
        &mut self,
        eng: &mut E,
        runs: &mut [Option<E::Run>],
        pre: &mut [Option<E::Pre>],
        lane: usize,
    ) -> Result<bool, String> {
        let mut p = pre[lane]
            .take()
            .ok_or("internal: a prefill turn for a lane that does not prefill")?;
        let t0 = Instant::now();
        // (this lane was taken out of `pre` above: it counts as prefilling for its own slice, as
        // it does for a middle slice settled in `settle`)
        let counts = |eng: &mut E, pre: &[Option<E::Pre>]| {
            (
                eng.lane_table().batch().len() as u64,
                reading(eng, pre).count() as u64 + 1,
            )
        };
        let started = match eng.prefill_slice(lane, &mut p) {
            Ok(Slice::More) => {
                pre[lane] = Some(p);
                self.slice_t0 = Some(t0);
                self.sched.slice_launched(lane);
                return Ok(false);
            }
            Ok(Slice::Ready(ready)) => {
                let (decoding, prefilling) = counts(eng, pre);
                let started = eng.finish_prefill(lane, p, ready);
                // (the readout and the first token were read back: nothing is in flight)
                self.slice_t0 = None;
                self.sched.slice_ended(lane, micros_since(t0), decoding, prefilling);
                started?
            }
            Err(e) => {
                // (the engine drained the streams and recorded the failure)
                let (decoding, prefilling) = counts(eng, pre);
                self.slice_t0 = None;
                self.sched.slice_ended(lane, micros_since(t0), decoding, prefilling);
                eng.fail_prefill(lane, p, e)?
            }
        };
        land_started(eng, runs, lane, started)?;
        Ok(true)
    }
}

/// Moves lane `lane` out of its prefill state once its prompt is in: decoding with `started`'s
/// run, drained when that run already ended, or failed and free when its request ended (`None`).
// TODO(rusty-bends-overhaul): a prefilling lane leaves the prefill state exactly once, to decode,
// drain or free, and holds a run exactly when it is not free.
pub(crate) fn land_started<E: SlicedLanes>(
    eng: &mut E,
    runs: &mut [Option<E::Run>],
    lane: usize,
    started: Option<E::Run>,
) -> Result<(), String> {
    let t = eng.lane_table_mut();
    match started {
        None => {
            t.fail(lane).map_err(|e| format!("lanes: {e}"))?;
            t.release(lane).map_err(|e| format!("lanes: {e}"))?;
        }
        Some(run) => {
            if E::run_done(&run) {
                t.finish(lane).map_err(|e| format!("lanes: {e}"))?;
            } else {
                t.prefilled(lane).map_err(|e| format!("lanes: {e}"))?;
            }
            runs[lane] = Some(run);
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A lane engine whose prompts are tile counts: a request of `tiles` tiles `cancel`led after
    /// `cancel_at` of them, or failing at tile `fail_at`, decoding `steps` steps.
    struct Mock {
        table: LaneTable,
        log: Vec<String>,
        in_flight: Option<usize>,
        drains: u64,
        /// The lane that waits.
        waiting: Option<usize>,
    }

    struct MockPre {
        left: u64,
        steps: u64,
        cancel_at: Option<u64>,
        fail_at: Option<u64>,
    }

    struct MockRun {
        steps: u64,
    }

    impl SlicedLanes for Mock {
        type Pre = MockPre;
        type Ready = bool;
        type Run = MockRun;

        fn lane_table(&self) -> &LaneTable {
            &self.table
        }
        fn lane_table_mut(&mut self) -> &mut LaneTable {
            &mut self.table
        }
        fn tiles_left(pre: &MockPre) -> u64 {
            pre.left
        }
        fn prefill_slice(&mut self, lane: usize, pre: &mut MockPre) -> Result<Slice<bool>, String> {
            assert!(
                self.in_flight.is_none_or(|l| l == lane),
                "another lane's tile is still in flight"
            );
            if pre.cancel_at == Some(pre.left) {
                self.in_flight = None;
                return Ok(Slice::Ready(true));
            }
            if pre.fail_at == Some(pre.left) {
                self.in_flight = None;
                return Err("tile failed".into());
            }
            pre.left -= 1;
            self.log.push(format!("P{lane}"));
            if pre.left == 0 {
                self.in_flight = None;
                Ok(Slice::Ready(false))
            } else {
                self.in_flight = Some(lane);
                Ok(Slice::More)
            }
        }
        fn finish_prefill(&mut self, _lane: usize, pre: MockPre, cancelled: bool) -> Result<Option<MockRun>, String> {
            Ok(Some(MockRun {
                steps: if cancelled { 0 } else { pre.steps },
            }))
        }
        fn fail_prefill(&mut self, lane: usize, _pre: MockPre, err: String) -> Result<Option<MockRun>, String> {
            self.log.push(format!("F{lane}:{err}"));
            Ok(None)
        }
        fn waits(&mut self, lane: usize) -> bool {
            self.waiting == Some(lane)
        }
        fn drain_prefill(&mut self) -> Result<(), String> {
            self.in_flight = None;
            self.drains += 1;
            Ok(())
        }
        fn run_done(run: &MockRun) -> bool {
            run.steps == 0
        }
    }

    fn pre(tiles: u64, steps: u64) -> MockPre {
        MockPre {
            left: tiles,
            steps,
            cancel_at: None,
            fail_at: None,
        }
    }

    /// Runs the lane loop until every lane is free; returns the engine's log (`P<lane>` prefill
    /// tiles, `D<lanes>` decode steps, `F<lane>` failures).
    fn drive(eng: &mut Mock, pres: Vec<MockPre>) -> Vec<String> {
        let n = eng.table.len();
        let mut drv = SliceDriver::new(n);
        let mut runs: Vec<Option<MockRun>> = (0..n).map(|_| None).collect();
        let mut pre: Vec<Option<MockPre>> = (0..n).map(|_| None).collect();
        for (lane, p) in pres.into_iter().enumerate() {
            drv.settle(eng, None, &pre).unwrap();
            eng.table.admit(lane, false).unwrap();
            pre[lane] = Some(p);
            drv.admitted(lane);
        }
        for _ in 0..10_000 {
            let batch = eng.table.batch();
            match drv.turn(eng, &pre, !batch.is_empty(), false).unwrap() {
                Turn::Idle => {}
                Turn::Prefill(lane) => {
                    drv.prefill(eng, &mut runs, &mut pre, lane).unwrap();
                }
                Turn::Decode => {
                    assert!(eng.in_flight.is_none(), "a decode step overlaps a tile");
                    let t0 = Instant::now();
                    eng.log.push(format!("D{batch:?}"));
                    for &l in &batch {
                        let run = runs[l].as_mut().unwrap();
                        run.steps -= 1;
                        if run.steps == 0 {
                            eng.table.finish(l).unwrap();
                        }
                    }
                    drv.step_ended(t0);
                }
            }
            for l in eng.table.drained() {
                runs[l] = None;
                eng.table.release(l).unwrap();
            }
            if eng.table.busy() == 0 {
                return std::mem::take(&mut eng.log);
            }
        }
        panic!("the lane loop does not end: {:?}", eng.log);
    }

    fn mock(n: usize) -> Mock {
        Mock {
            table: LaneTable::new(n),
            log: Vec::new(),
            in_flight: None,
            drains: 0,
            waiting: None,
        }
    }

    #[test]
    fn a_decoding_lane_steps_between_another_lanes_prefill_tiles() {
        let mut eng = mock(2);
        let log = drive(&mut eng, vec![pre(1, 40), pre(6, 1)]);
        // lane 0 decodes as soon as its one-tile prompt is in; lane 1's six tiles interleave with
        // its steps instead of running back to back
        let first_d = log.iter().position(|s| s.starts_with('D')).unwrap();
        let last_p1 = log.iter().rposition(|s| s == "P1").unwrap();
        assert!(first_d < last_p1, "lane 1's tiles ran back to back: {log:?}");
        assert_eq!(log.iter().filter(|s| *s == "P1").count(), 6);
        assert!(eng.in_flight.is_none());
    }

    /// A lane that waits for work beside the card has no turn, whatever it has left: the other prompt
    /// is read, and the card is idle when it is all that is left.
    #[test]
    fn a_waiting_lane_has_no_turn() {
        let mut eng = mock(2);
        eng.waiting = Some(0);
        let mut drv = SliceDriver::new(2);
        let mut runs: Vec<Option<MockRun>> = vec![None, None];
        let mut waits: Vec<Option<MockPre>> = vec![Some(pre(1, 3)), Some(pre(2, 3))];
        for lane in 0..2 {
            eng.table.admit(lane, false).unwrap();
            drv.admitted(lane);
        }
        for _ in 0..2 {
            assert_eq!(drv.turn(&mut eng, &waits, false, false).unwrap(), Turn::Prefill(1));
            drv.prefill(&mut eng, &mut runs, &mut waits, 1).unwrap();
        }
        assert_eq!(drv.turn(&mut eng, &waits, true, false).unwrap(), Turn::Decode);
        drv.step_ended(Instant::now() - std::time::Duration::from_secs(1));
        assert_eq!(drv.turn(&mut eng, &waits, true, false).unwrap(), Turn::Decode);
        assert_eq!(drv.turn(&mut eng, &waits, false, false).unwrap(), Turn::Idle);
        eng.waiting = None;
        assert_eq!(drv.turn(&mut eng, &waits, true, false).unwrap(), Turn::Prefill(0));
    }

    #[test]
    fn a_cancelled_prompt_drains_its_lane_without_decoding() {
        let mut eng = mock(1);
        let mut p = pre(5, 3);
        p.cancel_at = Some(3);
        let log = drive(&mut eng, vec![p]);
        assert_eq!(log, ["P0", "P0"], "two tiles, then the cancel ends the request");
        assert_eq!(eng.table.busy(), 0);
    }

    #[test]
    fn a_failed_slice_frees_its_lane_and_the_others_go_on() {
        let mut eng = mock(2);
        let mut bad = pre(4, 3);
        bad.fail_at = Some(2);
        let log = drive(&mut eng, vec![bad, pre(2, 2)]);
        assert!(log.iter().any(|s| s == "F0:tile failed"), "{log:?}");
        assert_eq!(log.iter().filter(|s| s.starts_with("D[1]")).count(), 2, "{log:?}");
        assert_eq!(eng.table.busy(), 0);
    }

    #[test]
    fn a_new_request_drains_the_tile_in_flight_first() {
        let mut eng = mock(2);
        let mut drv = SliceDriver::new(2);
        let mut runs: Vec<Option<MockRun>> = vec![None, None];
        let mut pre: Vec<Option<MockPre>> = vec![None, None];
        eng.table.admit(0, false).unwrap();
        pre[0] = Some(super::tests::pre(3, 1));
        drv.admitted(0);
        assert_eq!(drv.turn(&mut eng, &pre, false, false).unwrap(), Turn::Prefill(0));
        assert!(!drv.prefill(&mut eng, &mut runs, &mut pre, 0).unwrap(), "tiles are left");
        assert_eq!(eng.in_flight, Some(0));
        // the same lane's next tile does not drain the one in flight
        assert_eq!(drv.turn(&mut eng, &pre, false, false).unwrap(), Turn::Prefill(0));
        assert_eq!(eng.drains, 0);
        drv.prefill(&mut eng, &mut runs, &mut pre, 0).unwrap();
        // admission does
        drv.settle(&mut eng, None, &pre).unwrap();
        assert_eq!((eng.drains, eng.in_flight), (1, None));
    }

    #[test]
    fn a_run_that_ended_at_its_first_token_drains_its_lane() {
        let mut eng = mock(1);
        let mut runs: Vec<Option<MockRun>> = vec![None];
        eng.table.admit(0, false).unwrap();
        land_started(&mut eng, &mut runs, 0, Some(MockRun { steps: 0 })).unwrap();
        assert_eq!(eng.table.drained(), [0]);
        assert!(runs[0].is_some());
        let mut eng = mock(1);
        eng.table.admit(0, false).unwrap();
        land_started(&mut eng, &mut runs, 0, None).unwrap();
        assert_eq!(eng.table.busy(), 0, "a request that ended frees its lane");
    }
}
