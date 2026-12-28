//! Fair card-turn queue, switch-hold scheduling, wait tickets, and parallel lane driver.

use super::*;

/// How far a request for the loaded model may jump the queue: no request is passed over once it has waited
/// `max_wait` or been passed over `max_skips` times. Read from the card-queue settings file
/// (`queue.conf`, keys `group_max_wait_min` and `group_max_skips`), the same file the card lock reads.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) struct TurnLimits {
    pub(super) max_wait: Duration,
    pub(super) max_skips: u32,
}

impl Default for TurnLimits {
    fn default() -> Self {
        Self {
            max_wait: Duration::from_secs(45 * 60),
            max_skips: 3,
        }
    }
}

impl TurnLimits {
    /// `key=value` lines, `#` starts a comment; a missing file, key or unparsable value keeps the default.
    pub(super) fn parse(text: &str) -> Self {
        let mut l = Self::default();
        for line in text.lines() {
            let line = line.split('#').next().unwrap_or("");
            let Some((k, v)) = line.split_once('=') else {
                continue;
            };
            let Ok(v) = v.trim().parse::<u64>() else {
                continue;
            };
            match k.trim() {
                "group_max_wait_min" => l.max_wait = Duration::from_secs(v.saturating_mul(60)),
                "group_max_skips" => l.max_skips = u32::try_from(v).unwrap_or(u32::MAX),
                _ => {}
            }
        }
        l
    }

    pub(super) fn read(path: Option<&Path>) -> Self {
        path.and_then(|p| fs::read_to_string(p).ok())
            .map(|t| Self::parse(&t))
            .unwrap_or_default()
    }
}

/// The chat server's card queue. Requests get the card in arrival order, except that a request for the
/// model already loaded goes ahead of older requests for another model, so the card is not unloaded and
/// reloaded between them. The model index is the whole configuration: every load option is fixed per model
/// at startup, and per-request settings (sampling, method) never reload the card. No request is passed over
/// beyond the `TurnLimits` of the settings file (the verified `turn_rank`: a due waiter goes first).
pub(super) struct TurnQueue {
    pub(super) mu: Mutex<TurnState>,
    pub(super) cv: Condvar,
    /// The clock the verified turn rules compare arrivals on (ns since this instant).
    pub(super) epoch: Instant,
}

impl Default for TurnQueue {
    fn default() -> Self {
        Self {
            mu: Mutex::default(),
            cv: Condvar::new(),
            epoch: Instant::now(),
        }
    }
}

#[derive(Default)]
pub(super) struct TurnState {
    pub(super) busy: bool,
    /// The card is to go back between two requests (`--card-fair-max-wait`): no turn starts and
    /// no lane session admits more.
    pub(super) gate: bool,
    pub(super) next_id: u64,
    pub(super) waiting: Vec<TurnWaiter>,
}

pub(super) struct TurnWaiter {
    pub(super) id: u64,
    pub(super) model: usize,
    pub(super) since: Instant,
    pub(super) skips: u32,
}

/// Snapshot of the currently resident model and its active anti-thrash switch-hold deadline.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct ResidentState {
    pub(super) ready: Option<usize>,
    pub(super) hold_until: Option<Instant>,
}

impl ResidentState {
    pub(super) fn unheld(ready: Option<usize>) -> Self {
        Self {
            ready,
            hold_until: None,
        }
    }

    // TODO(rusty-bends-overhaul): prove hold_remaining is Some(>0) iff ready.is_some() and now < hold_until.
    pub(super) fn hold_remaining(&self, now: Instant) -> Option<Duration> {
        let _ = self.ready?;
        let until = self.hold_until?;
        until.checked_duration_since(now).filter(|d| !d.is_zero())
    }

    pub(super) fn is_held_for(&self, model: usize, now: Instant) -> bool {
        self.ready == Some(model) && self.hold_remaining(now).is_some()
    }
}

/// May no request pass `w` over any more (the verified `turn_due`)?
pub(super) fn waiter_due(w: &TurnWaiter, now: Instant, lim: TurnLimits) -> bool {
    let ms = |d: Duration| u64::try_from(d.as_millis()).unwrap_or(u64::MAX);
    crate::core::lanes::waiter_due(
        ms(now.duration_since(w.since)),
        ms(lim.max_wait),
        u64::from(w.skips),
        u64::from(lim.max_skips),
    )
}

/// The waiter that gets the card next, honoring any active anti-thrash switch hold.
// TODO(rusty-bends-overhaul): prove that while hold_remaining(now).is_some() for ready == Some(r),
// only waiters with w.model == r can be selected (in arrival order), never a different model,
// and once now >= hold_until, standard verified turn_rank resumes without starving non-resident waiters.
pub(super) fn next_turn_with_hold(
    waiting: &[TurnWaiter],
    resident: ResidentState,
    now: Instant,
    lim: TurnLimits,
) -> Option<usize> {
    if let Some(r) = resident.ready {
        if resident.hold_remaining(now).is_some() {
            return waiting.iter().position(|w| w.model == r);
        }
    }
    crate::core::lanes::next_turn_of(
        waiting
            .iter()
            .map(|w| (waiter_due(w, now, lim), resident.ready == Some(w.model))),
    )
}

/// The waiter that gets the card next: its position in `waiting` (arrival order).
#[cfg(test)]
pub(super) fn next_turn(
    waiting: &[TurnWaiter],
    ready: Option<usize>,
    now: Instant,
    lim: TurnLimits,
) -> Option<usize> {
    next_turn_with_hold(waiting, ResidentState::unheld(ready), now, lim)
}

/// Holding the card: dropping it hands the card to the next waiter.
pub(super) struct Turn<'a>(pub(super) &'a TurnQueue);

impl Drop for Turn<'_> {
    fn drop(&mut self) {
        self.0.mu.lock().unwrap().busy = false;
        self.0.cv.notify_all();
    }
}

impl TurnQueue {
    /// Waits for this request's turn on the card. `ready` reads the model loaded now (it takes the slot
    /// lock; this queue's lock is always taken first).
    #[cfg(test)]
    pub(super) fn acquire(
        &self,
        model: usize,
        ready: impl Fn() -> Option<usize>,
        limits: impl Fn() -> TurnLimits,
    ) -> Turn<'_> {
        self.acquire_from(model, Instant::now(), ready, limits)
    }

    /// [`Self::acquire`] for a request that may be cancelled while it waits: `gone` turns true
    /// when it is (polled at least once a second, and on [`Self::wake`]). `None`: it left the
    /// queue without the card.
    pub(super) fn acquire_unless(
        &self,
        model: usize,
        resident: impl Fn() -> ResidentState,
        limits: impl Fn() -> TurnLimits,
        gone: impl Fn() -> bool,
    ) -> Option<Turn<'_>> {
        self.wait_turn(model, Instant::now(), resident, limits, gone)
    }

    /// [`Self::acquire`] for a waiter that has waited since `since` (a lane/embed session queues at
    /// its oldest request's arrival), leaving the queue cleanly if `gone` returns true.
    pub(super) fn acquire_from_unless(
        &self,
        model: usize,
        since: Instant,
        resident: impl Fn() -> ResidentState,
        limits: impl Fn() -> TurnLimits,
        gone: impl Fn() -> bool,
    ) -> Option<Turn<'_>> {
        self.wait_turn(model, since, resident, limits, gone)
    }

    /// [`Self::acquire`] for a waiter that has waited since `since` (a lane session queues at its
    /// oldest request's arrival): it takes its place in arrival order.
    #[cfg(test)]
    pub(super) fn acquire_from(
        &self,
        model: usize,
        since: Instant,
        ready: impl Fn() -> Option<usize>,
        limits: impl Fn() -> TurnLimits,
    ) -> Turn<'_> {
        self.wait_turn(
            model,
            since,
            || ResidentState::unheld(ready()),
            limits,
            || false,
        )
        .expect("a waiter that never gives up gets its turn")
    }

    /// Closes (`true`) or opens the gate that stops every turn from starting while the card is to
    /// go back between two requests.
    // TODO(rusty-bends-overhaul): while the gate is closed no waiter is granted a turn and blocks()
    // is true; opening it grants the next turn by the unchanged turn rules.
    pub(super) fn set_gate(&self, closed: bool) {
        let mut st = self.mu.lock().unwrap();
        if std::mem::replace(&mut st.gate, closed) && !closed {
            drop(st);
            self.cv.notify_all();
        }
    }

    /// Wakes every waiter, so one whose request was cancelled leaves the queue now.
    pub(super) fn wake(&self) {
        self.cv.notify_all();
    }

    pub(super) fn wait_turn(
        &self,
        model: usize,
        since: Instant,
        resident: impl Fn() -> ResidentState,
        limits: impl Fn() -> TurnLimits,
        gone: impl Fn() -> bool,
    ) -> Option<Turn<'_>> {
        let mut st = self.mu.lock().unwrap();
        let id = st.next_id;
        st.next_id += 1;
        let at = st.waiting.partition_point(|w| w.since <= since);
        st.waiting.insert(
            at,
            TurnWaiter {
                id,
                model,
                since,
                skips: 0,
            },
        );
        loop {
            if gone() {
                // it leaves its place; the waiters behind it may now be next
                st.waiting.retain(|w| w.id != id);
                drop(st);
                self.cv.notify_all();
                return None;
            }
            let now = Instant::now();
            let res = resident();
            if !st.busy && !st.gate {
                if let Some(pos) = next_turn_with_hold(&st.waiting, res, now, limits()) {
                    if st.waiting[pos].id == id {
                        // the waiters it takes the card before, that arrived first, were passed
                        // over once more (the verified rule a lane session's admissions use)
                        let at = self.clock(st.waiting[pos].since);
                        for (i, w) in st.waiting.iter_mut().enumerate() {
                            if i != pos {
                                let passed =
                                    crate::core::lanes::passes_over(self.clock(w.since), at);
                                w.skips = crate::core::lanes::skips_after(w.skips, passed);
                            }
                        }
                        st.waiting.remove(pos);
                        st.busy = true;
                        return Some(Turn(self));
                    }
                }
            }
            // Wake on the earlier of 1s (cancellation/limit polling) or active hold expiry.
            let wait = match res.hold_remaining(now) {
                Some(rem) if rem < Duration::from_secs(1) => rem,
                _ => Duration::from_secs(1),
            };
            st = self.cv.wait_timeout(st, wait).unwrap().0;
        }
    }

    /// An arrival on the clock the verified turn rules compare (ns since the queue began).
    pub(super) fn clock(&self, t: Instant) -> u64 {
        u64::try_from(t.saturating_duration_since(self.epoch).as_nanos()).unwrap_or(u64::MAX)
    }

    /// [lanes] Would admitting a request for `model` that arrived at `since` pass over a waiter
    /// whose turn is due? Never blocks while `model` is actively held by its switch hold.
    pub(super) fn blocks_for(&self, model: usize, since: Instant, resident: ResidentState, lim: TurnLimits) -> bool {
        if resident.is_held_for(model, Instant::now()) {
            return false;
        }
        self.blocks(since, lim)
    }

    /// [lanes] Would admitting a request that arrived at `since` pass over a waiter whose turn
    /// is due? (A lane session admits nothing more then.) Every waiter counts, not only the
    /// first: a lane session that queued again stands among them in arrival order.
    pub(super) fn blocks(&self, since: Instant, lim: TurnLimits) -> bool {
        let st = self.mu.lock().unwrap();
        if st.gate {
            return true;
        }
        let now = Instant::now();
        st.waiting.iter().any(|w| {
            crate::core::lanes::admission_blocked(
                waiter_due(w, now, lim),
                self.clock(w.since),
                self.clock(since),
            )
        })
    }

    /// [lanes] A lane session admitted a request that arrived at `since`: every waiter it passes
    /// over (one that arrived first) was passed over once more, as when a request of the loaded
    /// model takes the card before them.
    pub(super) fn passed_over(&self, since: Instant) {
        let at = self.clock(since);
        let mut st = self.mu.lock().unwrap();
        for w in st.waiting.iter_mut() {
            let passed = crate::core::lanes::passes_over(self.clock(w.since), at);
            w.skips = crate::core::lanes::skips_after(w.skips, passed);
        }
    }
}

/// One chat request's place in the card queue: counted in `EngineSlot::waiting` from its arrival
/// until it holds the card, and removed on any early exit (load error, client gone).
pub(super) struct WaitTicket<'a> {
    pub(super) state: &'a AppState,
    pub(super) _foreground: Option<crate::dfusion::Foreground<'a>>,
    pub(super) idx: usize,
    pub(super) counted: bool,
    /// A batch request's ticket (`batches::note_waiting`).
    pub(super) batch: bool,
}

impl<'a> WaitTicket<'a> {
    pub(super) fn enter(state: &'a AppState, idx: usize) -> Self {
        let foreground = {
            let mut s = state.slot.lock().unwrap();
            if let Some(w) = s.waiting.get_mut(idx) {
                *w += 1;
            }
            let batch = batches::note_waiting(state);
            // a running turn prefill gives way (set under the slot lock: `turn_prefill::run`)
            state.turn.cancel.store(true, Ordering::SeqCst);
            (state.dfusion.as_ref().map(|(_, f)| f.foreground()), batch)
        };
        let (foreground, batch) = foreground;
        state.publish_engine_event();
        Self {
            state,
            _foreground: foreground,
            idx,
            counted: true,
            batch,
        }
    }

    /// Leaves the queue under the caller's slot lock, so `running` and `waiting` move together.
    pub(super) fn leave(&mut self, s: &mut EngineSlot) {
        if std::mem::take(&mut self.counted) {
            if let Some(w) = s.waiting.get_mut(self.idx) {
                *w = w.saturating_sub(1);
            }
            if self.batch {
                batches::left_waiting(self.state);
            }
        }
    }
}

impl Drop for WaitTicket<'_> {
    fn drop(&mut self) {
        if self.counted {
            match self.state.slot.lock() {
                Ok(mut s) => self.leave(&mut s),
                // (a second panic in a request that ends by one would end the server beside its worker)
                Err(p) => return self.leave(&mut p.into_inner()),
            }
            self.state.publish_engine_event();
        }
    }
}

/// The lane session of model `idx` (`--parallel`): takes the card's turn, loads the model and
/// hands the model's waiting requests to the engine's lanes until no lane is busy and nothing
/// waits. Started by the request that found no session running (`lanes::LaneHub::submit`). When
/// the oldest waiter for the card becomes due, the session lets its lanes drain, hands the turn
/// back and waits for its next one.
pub(super) fn drive_lanes(state: Arc<AppState>, idx: usize) {
    let limits = || TurnLimits::read(state.cfg.queue_config.as_deref());
    loop {
        // queued at the arrival of the oldest request it serves, so a session that handed the
        // card back keeps its requests' place in line
        let since = state.lanes.oldest(idx).unwrap_or_else(Instant::now);
        let Some(turn) = state.turns.acquire_from_unless(
            idx,
            since,
            || state.resident_state(),
            limits,
            || !state.lanes.drop_cancelled(idx),
        ) else {
            if state.lanes.end_if_empty(idx) {
                return;
            }
            continue;
        };
        // a member of the card queue stops waiting once no lane request waits any more
        let gave_up = std::cell::Cell::new(false);
        let cancelled = || {
            gave_up.set(!state.lanes.drop_cancelled(idx));
            gave_up.get()
        };
        if let Err(e) = state.ensure_loaded_with(idx, false, &cancelled, &cancelled) {
            drop(turn);
            if gave_up.get() {
                // every request was cancelled: the session ends, unless one has just arrived
                if state.lanes.end_if_empty(idx) {
                    return;
                }
                continue;
            }
            state.lanes.fail_waiting(idx, &e);
            return;
        }
        let op = state.card_op.lock().unwrap();
        let engine = {
            let mut s = state.slot.lock().unwrap();
            match s.engine.take() {
                Some(e) if s.resident_idx == Some(idx) => {
                    // the session counts as an active request while it runs (no idle release)
                    s.active_requests = crate::core::lanes::session_active(0);
                    s.last_activity = Instant::now();
                    Some(e)
                }
                other => {
                    s.engine = other;
                    None
                }
            }
        };
        let Some(mut engine) = engine else {
            drop(op);
            drop(turn);
            state
                .lanes
                .fail_waiting(idx, "model unloaded concurrently; retry request");
            return;
        };
        state.publish_engine_event();
        let mut feed = state.lanes.feed(idx, engine.vision_shares_decode_rope());
        feed.media_beside = engine.lanes_keep_media();
        let st = &state;
        let mut last_busy = crate::core::lanes::session_active(0);
        feed.on_lanes = Some(Box::new(move |busy| {
            let busy = crate::core::lanes::session_active(busy);
            if busy != last_busy {
                last_busy = busy;
                {
                    let mut s = st.slot.lock().unwrap();
                    s.active_requests = busy;
                    s.last_activity = Instant::now();
                }
                st.publish_engine_event();
            }
        }));
        // the queue settings are read once per turn, like the turn queue's own
        let lim = limits();
        feed.blocks = Some(Box::new(move |since| {
            st.turns.blocks_for(idx, since, st.resident_state(), lim)
        }));
        feed.on_admit = Some(Box::new(move |since| st.turns.passed_over(since)));
        // the session's requests read the engine's profile block (HBM flow, step split) here:
        // the engine is on this thread, not theirs
        state
            .lanes
            .set_profile(idx, engine.live_profile().filter(|h| h.is_live()));
        let res = engine.serve_lanes(&mut feed);
        state.lanes.set_profile(idx, None);
        let (ended, yielded, taken) = (feed.ended, feed.yielded, feed.taken);
        drop(feed);
        let poisoned = engine.is_poisoned();
        if poisoned {
            let why = res
                .err()
                .unwrap_or_else(|| "engine stream drain failed; engine discarded".to_string());
            let full_why = state.dispose_poisoned_engine(engine, why, false);
            drop(op);
            drop(turn);
            eprintln!(
                "[server] lane session of '{}' poisoned after failed drain: {full_why}",
                state.models[idx].id
            );
            state.publish_engine_event();
            // The requests that came while the engine closed had no part in it. Where the card is well
            // the model is loaded again for them, as for one that comes a moment later.
            // TODO(rusty-bends-overhaul): every load follows a session that ended a request of its own, so
            // no request is loaded for twice without one more failing.
            if taken && state.slot.lock().unwrap().teardown_failed.is_none() {
                state.lanes.engine_gone(idx);
                if state.lanes.end_if_empty(idx) {
                    return;
                }
                continue;
            }
            state.lanes.fail_waiting(idx, &full_why);
            state.publish_engine_event();
            return;
        }
        let prefix = engine.prefix_stats();
        let host_tier = engine.host_tier_facts();
        {
            let mut s = state.slot.lock().unwrap();
            s.engine = Some(engine);
            s.prefix = prefix;
            s.host_tier = host_tier;
            s.idle_due = state.host_cache.is_some();
            s.active_requests = 0;
            s.last_activity = Instant::now();
        }
        drop(op);
        drop(turn);
        if let Err(e) = &res {
            eprintln!(
                "[server] lane session of '{}' failed: {e}",
                state.models[idx].id
            );
        }
        state.publish_engine_event();
        match crate::verified::ln_session_after(res.is_ok(), yielded, ended) {
            // the waiter that is due takes the card; this session's requests wait for its next turn
            crate::verified::SessionAfter::SaAgain => continue,
            // the engine stopped before its feed ended the session: what still waits fails
            crate::verified::SessionAfter::SaFail => {
                let why = res
                    .err()
                    .unwrap_or_else(|| "the lane session ended".to_string());
                state.lanes.fail_waiting(idx, &why);
                state.publish_engine_event();
                return;
            }
            crate::verified::SessionAfter::SaDone => {
                // the session's connections ended while it held the card: the host-RAM tier's
                // save of every lane gets its idle time now
                state.idle_work();
                return;
            }
        }
    }
}
