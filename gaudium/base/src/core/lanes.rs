//! Lanes of one loaded engine (`--parallel N`): several requests at once, each in a lane of its
//! own (its own K/V rows, recurrent state and prefix table), decoded together in batched steps.
//!
//! The decision crate handles the lane lifecycle, routing and the slot table of a step in
//! `gaudium/decisions/src/lanes.rs`, admission in `gaudium/decisions/src/lifecycle.rs` and turn selection in
//! `gaudium/decisions/src/lane_turns.rs`. This module keeps the table and accounts for whole decode steps.

/// Maximum concurrent lanes admitted by the core lane table.
pub const MAX_LANES: u64 = 16;

use crate::decisions::{
    lane_can_admit, ln_admission_blocked, ln_allows, ln_in_batch, ln_is_drain,
    ln_is_free, ln_lanes_fit,
    ln_passes_over, ln_route_better, ln_route_eligible, ln_run_done, ln_session_ends,
    ln_session_next, ln_session_starts, ln_step, ln_step_chunks, lt_drain_before, lt_owed_after_slice, lt_owed_after_step, lt_prefill_before,
    lt_prefill_overdue, lt_slice_clock, lt_turn, turn_due, LaneEvent, LaneState, LaneTurn, SessionMove,
};

/// Splits a slot-prefixed tensor name `s{j}_<rest>` into `(j, rest)`.
pub fn slot_bound(name: &str) -> Option<(usize, &str)> {
    let rest = name.strip_prefix('s')?;
    let sep = rest.find('_')?;
    if sep == 0 {
        return None;
    }
    let j: usize = rest[..sep].parse().ok()?;
    Some((j, &rest[sep + 1..]))
}

/// What a free lane offers a request (routing).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct Offer {
    /// Prompt rows the lane would take over (its prefill resumes there).
    pub resume: u64,
    /// Rows of the lane's held prompt that the request shares.
    pub shared: u64,
    /// Rows of the lane's held prompt the request would destroy (held, not shared).
    pub loss: u64,
}

/// The lane that makes the best offer by the verified order, of `(lane, offer, when it was used last)`.
pub fn best_offer(offers: impl Iterator<Item = (usize, Offer, u64)>) -> Option<usize> {
    let better = |a: &(usize, Offer, u64), b: &(usize, Offer, u64)| {
        ln_route_better(a.1.resume, a.1.loss, a.1.shared, a.2, b.1.resume, b.1.loss, b.1.shared, b.2)
    };
    offers.reduce(|best, x| if better(&x, &best) { x } else { best }).map(|b| b.0)
}

/// A transition the lane lifecycle does not allow (the lane is left as it was).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct LaneError {
    pub lane: usize,
    pub from: LaneState,
    pub event: LaneEvent,
}

impl std::fmt::Display for LaneError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "lane {}: {:?} does not allow {:?}",
            self.lane, self.from, self.event
        )
    }
}

/// The lanes of one engine: their states, whether a lane runs an exclusive (image) request,
/// and when each was last used (routing prefers the lane used longest ago between equals).
#[derive(Debug, Clone)]
pub struct LaneTable {
    states: Vec<LaneState>,
    exclusive: Vec<bool>,
    stamps: Vec<u64>,
    clock: u64,
}

impl LaneTable {
    /// `n` free lanes (a count from the verified `ln_served_lanes`, at least one).
    pub fn new(n: usize) -> Self {
        Self {
            states: vec![LaneState::LnFree; n],
            exclusive: vec![false; n],
            stamps: vec![0; n],
            clock: 0,
        }
    }

    pub fn len(&self) -> usize {
        self.states.len()
    }

    pub fn is_empty(&self) -> bool {
        self.states.is_empty()
    }

    pub fn state(&self, lane: usize) -> LaneState {
        self.states[lane]
    }

    /// Lanes that hold a request (any state but free).
    pub fn busy(&self) -> u64 {
        self.states.iter().filter(|&&s| !ln_is_free(s)).count() as u64
    }

    /// A busy lane runs a request that must run alone.
    pub fn exclusive_active(&self) -> bool {
        self.states
            .iter()
            .zip(&self.exclusive)
            .any(|(&s, &x)| x && !ln_is_free(s))
    }

    /// May a request (`exclusive`: it has images and must run alone) be admitted now?
    pub fn can_admit(&self, exclusive: bool) -> bool {
        lane_can_admit(
            self.busy(),
            self.len() as u64,
            self.exclusive_active(),
            exclusive,
        )
    }

    /// The lane a request goes to: among the lanes routing may use, the [`best_offer`].
    /// `reuse(lane)` = what that lane offers the request: [`Offer`]. `None`: no lane is free.
    pub fn route(&self, reuse: impl Fn(usize) -> Offer) -> Option<usize> {
        let free = self.states.iter().enumerate().filter(|(_, &s)| ln_route_eligible(s));
        best_offer(free.map(|(i, _)| (i, reuse(i), self.stamps[i])))
    }

    fn apply(&mut self, lane: usize, event: LaneEvent) -> Result<LaneState, LaneError> {
        let from = self.states[lane];
        if !ln_allows(from, event) {
            return Err(LaneError { lane, from, event });
        }
        let next = ln_step(from, event);
        self.states[lane] = next;
        Ok(next)
    }

    /// A request enters a free lane.
    pub fn admit(&mut self, lane: usize, exclusive: bool) -> Result<(), LaneError> {
        self.apply(lane, LaneEvent::EvLnAdmit)?;
        self.exclusive[lane] = exclusive;
        self.clock = crate::decisions::ln_admit_clock(self.clock);
        self.stamps[lane] = self.clock;
        Ok(())
    }

    /// After a failed session: every lane's request ended with the error, and every lane is
    /// free again, each through the verified lifecycle (a busy lane fails, then is released).
    pub fn fail_all(&mut self) -> Result<(), LaneError> {
        for lane in 0..self.states.len() {
            let s = self.states[lane];
            if ln_is_free(s) {
                continue;
            }
            if !ln_is_drain(s) {
                self.fail(lane)?;
            }
            self.release(lane)?;
        }
        Ok(())
    }

    /// The lane's prompt is prefilled: it decodes from now on.
    pub fn prefilled(&mut self, lane: usize) -> Result<(), LaneError> {
        self.apply(lane, LaneEvent::EvLnPrefilled).map(|_| ())
    }

    /// The lane's request ended (stop, length or cancel).
    pub fn finish(&mut self, lane: usize) -> Result<(), LaneError> {
        self.apply(lane, LaneEvent::EvLnFinish).map(|_| ())
    }

    /// The lane's request failed.
    pub fn fail(&mut self, lane: usize) -> Result<(), LaneError> {
        self.apply(lane, LaneEvent::EvLnFail).map(|_| ())
    }

    /// The lane's report is delivered: the lane is free again.
    pub fn release(&mut self, lane: usize) -> Result<(), LaneError> {
        self.apply(lane, LaneEvent::EvLnRelease)?;
        self.exclusive[lane] = false;
        Ok(())
    }

    /// Lanes that take part in the next decode step, in lane order.
    pub fn batch(&self) -> Vec<usize> {
        (0..self.len())
            .filter(|&i| ln_in_batch(self.states[i]))
            .collect()
    }

    /// Lanes whose request ended and whose report waits to be delivered.
    pub fn drained(&self) -> Vec<usize> {
        (0..self.len())
            .filter(|&i| ln_is_drain(self.states[i]))
            .collect()
    }

    /// Does lane `lane` hold a request?
    pub fn is_busy(&self, lane: usize) -> bool {
        !ln_is_free(self.states[lane])
    }

    /// Short name of a lane's state (`/slots`).
    pub fn state_name(&self, lane: usize) -> &'static str {
        match self.states[lane] {
            LaneState::LnFree => "free",
            LaneState::LnPrefill => "prefill",
            LaneState::LnDecode => "decode",
            LaneState::LnDrain => "done",
        }
    }
}

/// The most decode time owed after one prefill slice, in microseconds: however long a slice
/// took (a lazy recipe compile inside it, a stall), a prefilling lane gets its next slice after
/// at most this much decoding.
pub const LANE_OWED_CAP_US: u64 = 4_000_000;

/// The prefill slices of other lanes a prefilling lane waits through before it gets one of its
/// own, whatever the others have left: the lane with the fewest tiles left goes first, and
/// this bounds what that costs a long prompt when shorter ones keep arriving.
pub const LANE_PREFILL_PATIENCE: u64 = 16;

/// How the lanes of one engine share the card while a prompt is prefilled tile by tile
/// (`gaudium/decisions/src/lane_turns.rs`): whose turn it is, the decode time the decoding lanes are owed
/// after a prefill slice, which prefilling lane goes first, and whether a tile is in flight.
/// Times are in microseconds.
#[derive(Debug, Clone)]
pub struct LaneSched {
    owed: u64,
    // Credit for the last whole decode step, valid for one more slice of the same mix.
    overpaid_us: u64,
    last_mix: (u64, u64),
    stamps: Vec<u64>,
    clock: u64,
    in_flight: Option<usize>,
}

impl LaneSched {
    /// The schedule of `n` lanes: nothing owed, nothing in flight, no lane sliced yet.
    pub fn new(n: usize) -> Self {
        Self {
            owed: 0,
            overpaid_us: 0,
            last_mix: (0, 0),
            stamps: vec![0; n],
            clock: 0,
            in_flight: None,
        }
    }

    /// What the lane loop does next. `prefilling`: a lane has prompt tiles left; `decoding`: a
    /// lane decodes; `ahead`: a decode step queued ahead is in flight.
    pub fn turn(&self, prefilling: bool, decoding: bool, ahead: bool) -> LaneTurn {
        lt_turn(prefilling, decoding, ahead, self.owed)
    }

    /// The lane that runs the next prefill slice, of the prefilling lanes given in lane order
    /// with the tiles each has left: a lane passed over for more than
    /// [`LANE_PREFILL_PATIENCE`] slices first, else the one with the fewest tiles left
    /// (`None`: no lane prefills).
    pub fn next_prefill(&self, prefilling: impl IntoIterator<Item = (usize, u64)>) -> Option<usize> {
        let mut best: Option<(usize, u64)> = None;
        for (lane, left) in prefilling {
            let first = best.is_none_or(|(b, b_left)| {
                lt_prefill_before(
                    self.overdue(lane),
                    self.overdue(b),
                    left,
                    self.stamps[lane],
                    b_left,
                    self.stamps[b],
                )
            });
            if first {
                best = Some((lane, left));
            }
        }
        best.map(|(lane, _)| lane)
    }

    /// A request entered lane `lane` to prefill: its wait for a slice counts from now.
    pub fn admitted(&mut self, lane: usize) {
        self.stamps[lane] = self.clock;
        // Replacing a cancelled request can leave the lane counts unchanged.
        self.last_mix = (0, 0);
    }

    fn overdue(&self, lane: usize) -> bool {
        lt_prefill_overdue(self.stamps[lane], self.clock, LANE_PREFILL_PATIENCE)
    }

    /// Must the tile in flight be drained before the next piece of work? `next`: the lane whose
    /// next prefill tile that work is (`None`: a decode step, or a new request entering a lane).
    pub fn must_drain(&self, next: Option<usize>) -> bool {
        lt_drain_before(
            self.in_flight.is_some(),
            next.is_some() && self.in_flight == next,
        )
    }

    /// Lane `lane` ran a prefill slice whose tile is still in flight: its wait for a slice
    /// starts again, and the decoding lanes are owed a step at least (the slice's time is not
    /// known before it is drained).
    pub fn slice_launched(&mut self, lane: usize) {
        self.stamp(lane);
        // The floor forces a drain before decoding. Charge the tile only at that drain.
        if self.in_flight.is_some() {
            self.last_mix = (0, 0);
        }
        self.in_flight = Some(lane);
        self.owed = 1;
    }

    /// The tile in flight is drained, `us` after its slice began, with `decoding` lanes decoding
    /// and `prefilling` lanes prefilling.
    pub fn slice_drained(&mut self, us: u64, decoding: u64, prefilling: u64) {
        self.in_flight = None;
        self.owe(us, decoding, prefilling);
    }

    /// Lane `lane` ran a prefill slice that ended drained (its prompt's last), in `us`.
    pub fn slice_ended(&mut self, lane: usize, us: u64, decoding: u64, prefilling: u64) {
        self.stamp(lane);
        self.in_flight = None;
        self.owe(us, decoding, prefilling);
    }

    /// The decoding lanes ran a step that took `us`.
    pub fn step_ended(&mut self, us: u64) {
        // An unopposed decoder earns no credit against future prompts.
        self.overpaid_us = if self.owed == 0 { 0 } else { us.saturating_sub(self.owed) };
        self.owed = lt_owed_after_step(self.owed, us);
    }

    /// The decode time owed before the next prefill slice.
    pub fn owed(&self) -> u64 {
        self.owed
    }

    /// The lane whose prefill tile is in flight.
    pub fn in_flight(&self) -> Option<usize> {
        self.in_flight
    }

    fn stamp(&mut self, lane: usize) {
        self.clock = lt_slice_clock(self.clock);
        self.stamps[lane] = self.clock;
    }

    fn owe(&mut self, us: u64, decoding: u64, prefilling: u64) {
        // (`None`: the share overflowed, which the cap rules out for any real lane count)
        let share = lt_owed_after_slice(us, decoding, prefilling, LANE_OWED_CAP_US)
            .unwrap_or(LANE_OWED_CAP_US);
        // TODO(proof #1217): credit excess once per unchanged mix, keeping 1..=LANE_OWED_CAP_US.
        let mix = (decoding, prefilling);
        self.owed = if decoding > 0 && prefilling > 0 && self.last_mix == mix {
            share.saturating_sub(self.overpaid_us).max(1)
        } else {
            share
        };
        self.overpaid_us = 0;
        self.last_mix = mix;
    }
}

/// Chunks a batched step covers when its slots need `need` (a lane owns `lane_chunks`).
pub fn step_chunks(need: u64, lane_chunks: u64) -> u64 {
    ln_step_chunks(need, lane_chunks)
}

/// Lanes of `lane_bytes` that fit beside `shared` bytes in `usable` bytes.
pub fn lanes_fit(lane_bytes: u64, shared: u64, usable: u64) -> u64 {
    ln_lanes_fit(lane_bytes, shared, usable)
}

/// Has a lane's request ended (end-of-sequence token, cancelled, or no budget left)?
pub fn run_done(eos: bool, cancelled: bool, remaining: u64) -> bool {
    ln_run_done(eos, cancelled, remaining)
}

/// What a running lane session does next: no lane busy (`idle`), a request `waiting`, its next
/// admission `blocked` (it would pass over a waiter for the card whose turn is due).
pub fn session_next(idle: bool, waiting: bool, blocked: bool) -> SessionMove {
    ln_session_next(idle, waiting, blocked)
}

/// Does a request that arrived at `request` pass over a waiter for the card that arrived at
/// `waiter` (both on one clock)?
pub fn passes_over(waiter: u64, request: u64) -> bool {
    ln_passes_over(waiter, request)
}

/// The waiter for the card that gets its next turn, among `waiting` in arrival order as
/// `(turn due, of the model loaded now)`: the best by the verified `turn_rank`, the first among
/// equals (`turn_better` is strict). `None`: nobody waits.
pub fn next_turn_of(waiting: impl IntoIterator<Item = (bool, bool)>) -> Option<usize> {
    let mut best: Option<(usize, u64)> = None;
    for (i, (due, loaded)) in waiting.into_iter().enumerate() {
        let r = crate::decisions::turn_rank(due, loaded);
        if best.is_none_or(|(_, b)| crate::decisions::turn_better(r, b)) {
            best = Some((i, r));
        }
    }
    best.map(|(i, _)| i)
}

/// A waiter's count of times passed over, after a turn that `passed` it over or not.
pub fn skips_after(skips: u32, passed: bool) -> u32 {
    u32::try_from(crate::decisions::ln_skips_after(u64::from(skips), passed)).unwrap_or(u32::MAX)
}

/// The active requests a running lane session counts with `busy` lanes busy.
pub fn session_active(busy: u64) -> u64 {
    crate::decisions::ln_session_active(busy)
}

/// Would admitting a request that arrived at `request` pass over the oldest waiter for the card
/// (arrived at `waiter`, its turn `due`)?
pub fn admission_blocked(due: bool, waiter: u64, request: u64) -> bool {
    ln_admission_blocked(due, waiter, request)
}

/// Is a waiter for the card due (no request passes it over any more)? `waited` / `max_wait` in
/// ms, `skips` / `max_skips` = times passed over.
pub fn waiter_due(waited: u64, max_wait: u64, skips: u64, max_skips: u64) -> bool {
    turn_due(waited, max_wait, skips, max_skips)
}

/// A request arrives for a model whose lane session is `active` or not: does it start one?
pub fn session_starts(active: bool) -> bool {
    ln_session_starts(active)
}

/// Does a lane session end, with no lane busy (`idle`) and a request `waiting` or not?
pub fn session_ends(idle: bool, waiting: bool) -> bool {
    ln_session_ends(idle, waiting)
}

/// Byte offset of slot `j`'s cursor in the host staging buffer of a step of `b` slots (after the
/// `b` token ids).
pub fn stage_cursor(b: u64, j: u64) -> u64 {
    crate::decisions::ln_stage_cursor(b, j)
}

/// Whether a lane slot runs a speculative verify step (`true`) or batched `K=0` (`false`).
pub fn slot_uses_spec(
    drafter_loaded: bool,
    host_picked: bool,
    spec_sampled_ok: bool,
    sampled: bool,
    want_logprobs: bool,
    spec_logprobs_ok: bool,
) -> bool {
    crate::decisions::ln_slot_uses_spec(
        drafter_loaded,
        host_picked,
        spec_sampled_ok,
        sampled,
        want_logprobs,
        spec_logprobs_ok,
    )
}

/// [`slot_uses_spec`] for a request that may have opted out of speculation (`spec_off`, the
/// request's `gaudium_method: "0"`): an opted-out slot always runs batched `K = 0`.
pub fn slot_uses_spec_req(
    spec_off: bool,
    drafter_loaded: bool,
    host_picked: bool,
    spec_sampled_ok: bool,
    sampled: bool,
    want_logprobs: bool,
    spec_logprobs_ok: bool,
) -> bool {
    crate::decisions::ln_slot_uses_spec_req(
        spec_off,
        drafter_loaded,
        host_picked,
        spec_sampled_ok,
        sampled,
        want_logprobs,
        spec_logprobs_ok,
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_lane_holds_one_request_from_admission_to_release() {
        let mut t = LaneTable::new(2);
        assert!(t.can_admit(false));
        t.admit(0, false).unwrap();
        assert!(
            t.admit(0, false).is_err(),
            "a busy lane takes no second request"
        );
        assert_eq!(t.busy(), 1);
        assert!(t.batch().is_empty(), "a prefilling lane is not stepped");
        t.prefilled(0).unwrap();
        assert_eq!(t.batch(), vec![0]);
        assert!(t.release(0).is_err(), "a decoding lane is not freed");
        t.finish(0).unwrap();
        assert!(t.batch().is_empty());
        assert_eq!(t.drained(), vec![0]);
        t.release(0).unwrap();
        assert_eq!(t.busy(), 0);
        assert_eq!(t.state_name(0), "free");
    }

    #[test]
    fn admission_follows_the_lane_gate() {
        let mut t = LaneTable::new(2);
        t.admit(0, false).unwrap();
        assert!(t.can_admit(false));
        assert!(!t.can_admit(true), "an image request waits for every lane");
        t.admit(1, false).unwrap();
        assert!(!t.can_admit(false), "all lanes busy");
        for l in 0..2 {
            t.prefilled(l).unwrap();
            t.finish(l).unwrap();
            t.release(l).unwrap();
        }
        t.admit(1, true).unwrap();
        assert!(t.exclusive_active());
        assert!(!t.can_admit(false), "nothing runs beside an image request");
        t.fail(1).unwrap();
        assert!(t.exclusive_active(), "until its report is delivered");
        t.release(1).unwrap();
        assert!(!t.exclusive_active());
        assert!(t.can_admit(true));
    }

    #[test]
    fn routing_weighs_rows_taken_over_against_rows_destroyed() {
        let off = |resume, shared, held: u64| Offer {
            resume,
            shared,
            loss: held - shared,
        };
        let mut t = LaneTable::new(3);
        // lane 1 used first, then lane 0, lane 2 never
        for l in [1, 0] {
            t.admit(l, false).unwrap();
            t.prefilled(l).unwrap();
            t.finish(l).unwrap();
            t.release(l).unwrap();
        }
        assert_eq!(t.route(|_| Offer::default()), Some(2), "the unused lane");
        // the lane holding the conversation
        assert_eq!(
            t.route(|l| if l == 0 {
                off(5120, 5200, 5200)
            } else {
                Offer::default()
            }),
            Some(0)
        );
        // a lane whose held conversation only shares a prefix: taking over 5120 rows would
        // destroy 11000 held ones, so an empty lane is the better place
        assert_eq!(
            t.route(|l| if l == 0 {
                off(5120, 5152, 16152)
            } else {
                Offer::default()
            }),
            Some(2)
        );
        // equal nets: more shared rows (then the lane used longest ago, above)
        assert_eq!(
            t.route(|l| if l == 1 {
                off(0, 70, 70)
            } else {
                Offer::default()
            }),
            Some(1)
        );
        assert_eq!(
            t.route(|l| off(0, u64::from(l == 0) * 70, u64::from(l == 0) * 70)),
            Some(0)
        );
        // a lane that would destroy held rows loses to one that destroys none
        assert_eq!(
            t.route(|l| if l == 0 { off(0, 0, 70) } else { off(0, 0, 0) }),
            Some(2)
        );
        t.admit(2, false).unwrap();
        assert_eq!(
            t.route(|_| off(5, 5, 5)),
            Some(1),
            "used longer ago than lane 0"
        );
        t.admit(1, false).unwrap();
        t.admit(0, false).unwrap();
        assert_eq!(t.route(|_| Offer::default()), None);
    }

    #[test]
    fn the_cards_next_turn_goes_to_a_due_waiter_then_the_loaded_model_then_arrival_order() {
        assert_eq!(next_turn_of([]), None);
        assert_eq!(next_turn_of([(false, false), (false, true), (true, false)]), Some(2));
        assert_eq!(next_turn_of([(false, false), (false, true), (false, true)]), Some(1));
        assert_eq!(next_turn_of([(false, false), (false, false)]), Some(0));
        assert_eq!(next_turn_of([(true, false), (true, true)]), Some(0), "the first due one");
    }

    #[test]
    fn the_lanes_arena_and_the_plans_shared_part() {
        use crate::decisions::{ln_lane_arena_bytes, ln_plan_shared};
        assert_eq!(ln_lane_arena_bytes(10, 0, 8), 80, "8 lanes of caches");
        assert_eq!(ln_lane_arena_bytes(10, 3, 4), 49, "and lanes 1..4's step buffers");
        assert_eq!(ln_lane_arena_bytes(10, 3, 1), 10, "one lane: the runtime's own buffers");
        assert_eq!(ln_plan_shared(100, 4, 10), 60);
    }

    /// Runs the lane loop's turns on a schedule: `tiles[l]` prefill tiles left per lane (each
    /// `tile_us` long), `steps` decode steps left for the decoding lanes (each `step_us`).
    /// Returns the turns taken, as `P<lane>` and `D`.
    fn run_turns(
        sched: &mut LaneSched,
        tiles: &mut [u64],
        mut steps: u64,
        tile_us: u64,
        step_us: u64,
    ) -> Vec<String> {
        let mut log = Vec::new();
        loop {
            let prefilling: Vec<usize> = (0..tiles.len()).filter(|&l| tiles[l] > 0).collect();
            let decoding = steps > 0;
            let next = sched.next_prefill(prefilling.iter().map(|&l| (l, tiles[l])));
            let turn = sched.turn(!prefilling.is_empty(), decoding, false);
            let own = if turn == LaneTurn::LtPrefill { next } else { None };
            if sched.must_drain(own) {
                sched.slice_drained(tile_us, u64::from(decoding), prefilling.len() as u64);
            }
            match turn {
                LaneTurn::LtIdle => return log,
                LaneTurn::LtPrefill => {
                    let lane = next.expect("a prefilling lane");
                    tiles[lane] -= 1;
                    if tiles[lane] == 0 {
                        sched.slice_ended(lane, tile_us, u64::from(decoding), prefilling.len() as u64);
                    } else {
                        sched.slice_launched(lane);
                    }
                    log.push(format!("P{lane}"));
                }
                LaneTurn::LtDecode => {
                    steps -= 1;
                    sched.step_ended(step_us);
                    log.push("D".to_string());
                }
            }
            assert!(log.len() < 10_000, "the schedule does not end");
        }
    }

    #[test]
    fn a_decoding_lane_steps_between_the_prefill_slices_of_another_lane() {
        // today's share: every busy lane the same time (a 1,500 ms tile, 30 ms steps)
        let mut sched = LaneSched::new(2);
        let mut tiles = [0, 4];
        let log = run_turns(&mut sched, &mut tiles, 400, 1_500_000, 30_000);
        let p: Vec<usize> = (0..log.len()).filter(|&i| log[i] == "P1").collect();
        assert_eq!(p.len(), 4, "every tile ran");
        for w in p.windows(2) {
            assert_eq!(w[1] - w[0] - 1, 50, "1,500 ms of 30 ms steps between two slices");
        }
        assert_eq!(log.iter().filter(|t| *t == "D").count(), 400, "and every step");
        assert_eq!(sched.in_flight(), None);
    }

    #[test]
    fn mixed_turns_round_the_total_decode_share_to_whole_steps() {
        // Times like the observed mixed turns: the step does not divide a tile evenly.
        // The last tile is the next prompt's first token, so count only earlier steps.
        for (tile, step) in [(86_000, 17_850), (131_000, 17_850), (30, 10)] {
            let mut remaining = [0, 61];
            let log = run_turns(&mut LaneSched::new(2), &mut remaining, 640, tile, step);
            let mut steps = 0;
            let mut tiles = 0_u64;
            for turn in log {
                if turn == "D" {
                    steps += 1;
                } else {
                    assert_eq!(turn, "P1");
                    assert_eq!(steps, (tiles * tile).div_ceil(step));
                    tiles += 1;
                }
            }
            assert_eq!((tiles, steps), (61, 640));
        }
    }

    #[test]
    fn rounding_never_skips_a_turn_or_charges_a_new_mix() {
        let mut paid = LaneSched::new(3);
        paid.slice_launched(1);
        paid.slice_drained(100, 1, 1);
        paid.step_ended(60);
        paid.step_ended(60);
        let next = |mut s: LaneSched, decoding, prefilling| {
            s.slice_launched(1);
            assert_eq!(s.turn(true, true, false), LaneTurn::LtDecode);
            s.slice_drained(100, decoding, prefilling);
            s.owed()
        };
        assert_eq!(next(paid.clone(), 1, 1), 80);
        assert_eq!(next(paid.clone(), 2, 1), 200);
        assert_eq!(next(paid.clone(), 1, 2), 50);
        let mut replaced = paid.clone();
        replaced.admitted(1);
        assert_eq!(next(replaced, 1, 1), 100);
        // An extra decode after prefill cancellation must not bank time.
        paid.step_ended(500);
        assert_eq!(next(paid.clone(), 1, 1), 100);
        paid.slice_ended(1, 100, 1, 1);
        paid.step_ended(u64::MAX);
        assert_eq!(next(paid, 1, 1), 1);
    }

    #[test]
    fn a_lone_prefill_runs_its_tiles_back_to_back_without_draining() {
        let mut sched = LaneSched::new(2);
        sched.slice_launched(1);
        assert_eq!(sched.in_flight(), Some(1));
        assert!(!sched.must_drain(Some(1)), "its own next tile overlaps it");
        assert!(sched.must_drain(Some(0)), "another lane's tile waits for it");
        assert!(sched.must_drain(None), "and so does a decode step or a new request");
        assert_eq!(sched.turn(true, false, false), LaneTurn::LtPrefill);
        // a lane that starts decoding meanwhile steps before the next tile
        assert_eq!(sched.turn(true, true, false), LaneTurn::LtDecode);
        sched.slice_drained(900_000, 1, 1);
        assert!(!sched.must_drain(None));
        assert_eq!(sched.owed(), 900_000);
        let mut tiles = [0, 3];
        let log = run_turns(&mut LaneSched::new(2), &mut tiles, 0, 1_000, 1_000);
        assert_eq!(log, ["P1", "P1", "P1"]);
    }

    #[test]
    fn the_prefilling_lane_with_fewer_tiles_left_goes_first_and_no_lane_starves() {
        let run = |tiles: &mut [u64]| run_turns(&mut LaneSched::new(tiles.len()), tiles, 0, 1_000_000, 30_000);
        // a short prompt is not held behind a long one, whichever lane it is on
        assert_eq!(run(&mut [5, 0, 2]), ["P2", "P2", "P0", "P0", "P0", "P0", "P0"]);
        assert_eq!(run(&mut [2, 0, 5]), ["P0", "P0", "P2", "P2", "P2", "P2", "P2"]);
        // of two equal prompts the one that started keeps going: its first token is not held
        // back to the end of both
        assert_eq!(run(&mut [3, 0, 3]), ["P0", "P0", "P0", "P2", "P2", "P2"]);
        // a long prompt beside a longer one: the longer one is passed over for today's patience
        // of 16 slices, then gets one of its own, so it never waits without bound
        assert_eq!(LANE_PREFILL_PATIENCE, 16, "today's patience");
        let log = run(&mut [40, 50]);
        let p1: Vec<usize> = (0..log.len()).filter(|&i| log[i] == "P1").collect();
        assert_eq!(p1[0], 17, "{log:?}");
        assert_eq!(p1[1], 35, "{log:?}");
        let first_end = log.iter().rposition(|t| t == "P0").unwrap();
        assert_eq!(first_end, 41, "the shorter prompt ends two slices later than alone");
        for w in p1.windows(2) {
            assert!(w[1] - w[0] <= 18, "never passed over for more than patience + 1 slices");
        }
        // a lane's wait counts from its admission, not from the last request that used the lane
        let mut sched = LaneSched::new(2);
        for _ in 0..40 {
            sched.slice_launched(0);
            sched.slice_drained(1, 0, 1);
        }
        sched.admitted(1);
        assert_eq!(sched.next_prefill([(0, 9), (1, 30)]), Some(0), "not overdue on arrival");
        assert_eq!(sched.next_prefill([(0, 30), (1, 9)]), Some(1));
        // three busy lanes: a decoding lane gets a third (half a slice per slice of the two)
        let mut sched = LaneSched::new(3);
        let mut tiles = [2, 0, 2];
        let log = run_turns(&mut sched, &mut tiles, 1_000, 1_000_000, 100_000);
        assert_eq!(&log[..4], ["P0", "D", "D", "D"], "{log:?}");
        assert_eq!(log[..12].iter().filter(|t| *t == "D").count(), 10);
        assert_eq!(log[6], "P0", "the lane with fewer tiles left goes on");
        // a slice that took very long owes no more than the cap, and never nothing
        let mut sched = LaneSched::new(2);
        sched.slice_launched(0);
        assert_eq!(sched.owed(), 1, "before its time is known: one step at least");
        sched.slice_drained(3_600_000_000, 1, 1);
        assert_eq!(sched.owed(), LANE_OWED_CAP_US);
        assert_eq!(LANE_OWED_CAP_US, 4_000_000, "today's cap");
        sched.slice_ended(0, 0, 1, 1);
        assert_eq!(sched.owed(), 1);
        sched.step_ended(0);
        assert_eq!(sched.owed(), 0, "a step too short to measure still pays");
        // a step queued ahead lands before any slice
        assert_eq!(sched.turn(true, true, true), LaneTurn::LtDecode);
    }

    #[test]
    fn a_failed_session_frees_every_lane_through_the_lifecycle() {
        let mut t = LaneTable::new(4);
        t.admit(0, false).unwrap(); // prefill
        t.admit(1, false).unwrap();
        t.prefilled(1).unwrap(); // decode
        t.admit(2, true).unwrap();
        t.prefilled(2).unwrap();
        t.finish(2).unwrap(); // drained
        t.fail_all().unwrap();
        assert_eq!(t.busy(), 0);
        assert!(!t.exclusive_active());
        assert_eq!(t.route(|_| Offer::default()).is_some(), true);
    }

    #[test]
    fn the_kept_positions_the_arena_the_host_tier_and_a_sessions_end() {
        use crate::decisions::{
            ln_host_tier_ok, ln_kv_arena_total, ln_lane_pfx_ask, ln_lane_pfx_bytes,
            ln_session_after, SessionAfter,
        };
        assert_eq!(ln_lane_pfx_bytes(8, 10, 4), 320);
        assert_eq!(ln_lane_pfx_ask(8, 4), 32);
        assert_eq!(ln_kv_arena_total(5, 7), 12);
        assert!(ln_host_tier_ok(1, false) && ln_host_tier_ok(0, false));
        assert!(!ln_host_tier_ok(2, false) && ln_host_tier_ok(2, true));
        assert!(matches!(ln_session_after(true, true, false), SessionAfter::SaAgain));
        assert!(matches!(ln_session_after(true, false, true), SessionAfter::SaDone));
        assert!(matches!(ln_session_after(true, false, false), SessionAfter::SaFail));
        assert!(matches!(ln_session_after(false, false, false), SessionAfter::SaFail));
        assert!(matches!(ln_session_after(false, false, true), SessionAfter::SaDone));
        assert!(
            matches!(ln_session_after(false, true, false), SessionAfter::SaFail),
            "an engine error after a yield fails the queued requests"
        );
    }

    #[test]
    fn the_batched_steps_buffers_as_the_arena_allocates_them() {
        use crate::decisions::{ln_lane_buf_bytes, ln_lane_bufs_add, ln_lane_io_bytes};
        assert_eq!(crate::decisions::ln_arena_unit(), 256);
        assert_eq!(ln_lane_buf_bytes(1), 256);
        assert_eq!(ln_lane_buf_bytes(256), 256);
        assert_eq!(ln_lane_buf_bytes(257), 512);
        assert_eq!(ln_lane_bufs_add(1000, 300), 1512);
        assert_eq!(ln_lane_io_bytes(3, 256), 768);
    }

    #[test]
    fn skips_and_the_sessions_active_count() {
        assert_eq!(skips_after(2, true), 3);
        assert_eq!(skips_after(2, false), 2);
        assert_eq!(skips_after(u32::MAX, true), u32::MAX, "saturates at the type's end");
        assert_eq!(session_active(0), 1, "a running session counts as one request");
        assert_eq!(session_active(3), 3);
    }

    #[test]
    fn a_step_advances_a_lanes_cursor_and_parity() {
        use crate::decisions::{ln_lane_cursor_next, ln_lane_parity_next};
        assert_eq!(ln_lane_cursor_next(70, 1, 1), 71, "one decode row");
        assert_eq!(ln_lane_cursor_next(70, 3, 8), 73, "three accepted of eight");
        assert_eq!(ln_lane_cursor_next(70, 9, 8), 78, "never past the rows written");
        assert_eq!(ln_lane_parity_next(0), 1);
        assert_eq!(ln_lane_parity_next(1), 0);
    }

    #[test]
    fn the_command_line_counts() {
        use crate::decisions::{ln_lanes_arg_ok, ln_prefix_arg_ok};
        let max = MAX_LANES;
        assert!(!ln_lanes_arg_ok(0, max));
        assert!(ln_lanes_arg_ok(1, max) && ln_lanes_arg_ok(max, max));
        assert!(!ln_lanes_arg_ok(max + 1, max) && !ln_lanes_arg_ok(u64::MAX, max));
        assert!(ln_prefix_arg_ok(0, 4096) && ln_prefix_arg_ok(4096, 4096));
        assert!(!ln_prefix_arg_ok(4097, 4096) && !ln_prefix_arg_ok(u64::MAX, 4096));
    }

    #[test]
    fn lanes_fit_and_sessions_start_and_end() {
        assert_eq!(lanes_fit(10, 20, 59), 3);
        assert_eq!(lanes_fit(10, 70, 59), 0);
        assert!(
            run_done(false, false, 0) && run_done(true, false, 9) && !run_done(false, false, 1)
        );
        assert!(session_starts(false) && !session_starts(true));
        assert!(
            session_ends(true, false) && !session_ends(true, true) && !session_ends(false, false)
        );
        assert_eq!(
            (1..=9).map(|n| step_chunks(n, 8)).collect::<Vec<_>>(),
            vec![1, 2, 4, 4, 8, 8, 8, 8, 8]
        );
        assert!(!crate::decisions::ln_vision_shares_rope(false, false));
        assert!(!crate::decisions::ln_vision_shares_rope(false, true));
        assert!(crate::decisions::ln_vision_shares_rope(true, false));
        assert!(!crate::decisions::ln_vision_shares_rope(true, true));
        for min_lanes in [2u64, 3, 4] {
            for n in [1u64, 2, 3, 4, 8] {
                assert_eq!(
                    crate::decisions::ln_use_per_lane_rope(n, min_lanes, true, true),
                    n > 1 && n >= min_lanes
                );
            }
        }
    }
}
