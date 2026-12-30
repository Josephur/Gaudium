//! Several requests in one engine: the life of a lane, routing, admission, step batches and what fits in memory.

use crate::{align_up, pc_boundary};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LaneState {
    LnFree,
    LnPrefill,
    LnDecode,
    LnDrain,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LaneEvent {
    EvLnAdmit,
    EvLnPrefilled,
    EvLnFinish,
    EvLnFail,
    EvLnRelease,
}

/// LnFree     no request (the lane may still hold the K/V rows and state of its last prompt)
/// LnPrefill  its request's prompt is being prefilled
/// LnDecode   its request decodes, one or more tokens per step
/// LnDrain    its request ended (stop, length, cancel or an error); the report is not delivered yet
#[inline]
pub fn ln_step(s: LaneState, ev: LaneEvent) -> LaneState {
    match (s, ev) {
        (LaneState::LnFree, LaneEvent::EvLnAdmit) => LaneState::LnPrefill,
        (LaneState::LnPrefill, LaneEvent::EvLnPrefilled) => LaneState::LnDecode,
        (LaneState::LnPrefill, LaneEvent::EvLnFinish) => LaneState::LnDrain,
        (LaneState::LnPrefill, LaneEvent::EvLnFail) => LaneState::LnDrain,
        (LaneState::LnDecode, LaneEvent::EvLnFinish) => LaneState::LnDrain,
        (LaneState::LnDecode, LaneEvent::EvLnFail) => LaneState::LnDrain,
        (LaneState::LnDrain, LaneEvent::EvLnRelease) => LaneState::LnFree,
        (st, _) => st,
    }
}

#[inline]
pub fn ln_is_free(s: LaneState) -> bool {
    match s {
        LaneState::LnFree => true,
        _ => false,
    }
}

#[inline]
pub fn ln_is_drain(s: LaneState) -> bool {
    match s {
        LaneState::LnDrain => true,
        _ => false,
    }
}

/// Lanes that run in a decode step.
#[inline]
pub fn ln_in_batch(s: LaneState) -> bool {
    match s {
        LaneState::LnDecode => true,
        _ => false,
    }
}

/// A free lane is where routing may send a new request.
#[inline]
pub fn ln_route_eligible(s: LaneState) -> bool {
    ln_is_free(s)
}

#[inline]
pub fn ln_eq(a: LaneState, b: LaneState) -> bool {
    match (a, b) {
        (LaneState::LnFree, LaneState::LnFree) => true,
        (LaneState::LnPrefill, LaneState::LnPrefill) => true,
        (LaneState::LnDecode, LaneState::LnDecode) => true,
        (LaneState::LnDrain, LaneState::LnDrain) => true,
        (_, _) => false,
    }
}

#[inline]
pub fn ln_ev_is_admit(ev: LaneEvent) -> bool {
    match ev {
        LaneEvent::EvLnAdmit => true,
        _ => false,
    }
}

#[inline]
pub fn ln_ev_is_release(ev: LaneEvent) -> bool {
    match ev {
        LaneEvent::EvLnRelease => true,
        _ => false,
    }
}

/// Does the lifecycle allow `ev` in state `s`? Every allowed event moves the lane; one it does not
/// allow leaves it where it was (the caller refuses it).
#[inline]
pub fn ln_allows(s: LaneState, ev: LaneEvent) -> bool {
    match (s, ev) {
        (LaneState::LnFree, LaneEvent::EvLnAdmit) => true,
        (LaneState::LnPrefill, LaneEvent::EvLnPrefilled) => true,
        (LaneState::LnPrefill, LaneEvent::EvLnFinish) => true,
        (LaneState::LnPrefill, LaneEvent::EvLnFail) => true,
        (LaneState::LnDecode, LaneEvent::EvLnFinish) => true,
        (LaneState::LnDecode, LaneEvent::EvLnFail) => true,
        (LaneState::LnDrain, LaneEvent::EvLnRelease) => true,
        (_, _) => false,
    }
}

/// Has a lane's request ended? It stopped at an end-of-sequence token, was cancelled, or has no
/// token left in its budget.
#[inline]
pub fn ln_run_done(eos: bool, cancelled: bool, remaining: u64) -> bool {
    ((eos) || (((cancelled) || (((remaining) == (0_u64))))))
}

/// A request arrives while a session is `active` or not: does it start one?
#[inline]
pub fn ln_session_starts(active: bool) -> bool {
    (!(active))
}

/// Byte offset of slot `j`'s cursor in the host staging buffer of a step of `b` slots: the
/// step's `b` token ids come first (4 bytes each), then one 64-byte block per slot.
#[inline]
pub fn ln_stage_cursor(b: u64, j: u64) -> u64 {
    ((b).checked_mul(64_u64).expect("a number past 64 bits")).checked_add((j).checked_mul(64_u64).expect("a number past 64 bits")).expect("a number past 64 bits")
}

/// Does the session end, with no lane busy (`idle`) and a request waiting or not?
#[inline]
pub fn ln_session_ends(idle: bool, waiting: bool) -> bool {
    ((idle) && ((!(waiting))))
}

/// Is a waiter for the card's turn due, so that no request may pass it over any more? It has waited
/// `waited` (ms) against at most `max_wait`, and been passed over `skips` times against at most
/// `max_skips`.
#[inline]
pub fn turn_due(waited: u64, max_wait: u64, skips: u64, max_skips: u64) -> bool {
    ((((waited) >= (max_wait))) || (((skips) >= (max_skips))))
}

/// How a waiter for the card ranks when the card's next turn is given: a waiter whose turn is
/// `due` first, then a waiter of the model `loaded` now (no reload), then the others. Between
/// equal ranks the waiter that arrived first takes the turn (`turn_better` is strict).
#[inline]
pub fn turn_rank(due: bool, loaded: bool) -> u64 {
    match due {
        true => 2_u64,
        false => match loaded {
        true => 1_u64,
        false => 0_u64,
    },
    }
}

/// Does a waiter of rank `a`, later in arrival order, take the turn from the best so far (`b`)?
#[inline]
pub fn turn_better(a: u64, b: u64) -> bool {
    ((a) > (b))
}

/// A waiter's skip count after the card's turn went to a request that `passed` it over or not.
#[inline]
pub fn ln_skips_after(skips: u64, passed: bool) -> u64 {
    match passed {
        true => (1_u64).checked_add(skips).expect("a number past 64 bits"),
        false => skips,
    }
}

/// The active requests a running lane session counts with `busy` lanes busy: at least one while it
/// holds the card (so the card is not released under it).
#[inline]
pub fn ln_session_active(busy: u64) -> u64 {
    (1_u64).max(busy)
}

/// Does a request that arrived at `request` pass over a waiter for the card that arrived at
/// `waiter` (both on one clock)? Only a waiter that arrived first is passed over.
#[inline]
pub fn ln_passes_over(waiter: u64, request: u64) -> bool {
    ((waiter) < (request))
}

/// Would admitting a session's next request (arrived at `request`) pass over the oldest waiter for
/// the card (arrived at `waiter`), whose turn is `due`?
#[inline]
pub fn ln_admission_blocked(due: bool, waiter: u64, request: u64) -> bool {
    ((due) && (ln_passes_over(waiter, request)))
}

/// Does a running session admit its next request, the admission being `blocked` or not?
#[inline]
pub fn ln_session_admits(blocked: bool) -> bool {
    (!(blocked))
}

/// Does a session hand the card's turn back now, with no lane busy (`idle`), its next admission
/// being `blocked`? It waits for its next turn then, keeping its requests queued.
#[inline]
pub fn ln_session_yields(idle: bool, blocked: bool) -> bool {
    ((idle) && (blocked))
}

/// A lane's next row after a step that wrote `rows` rows at `cursor` and emitted `emitted`
/// tokens: it moves past the rows the step accepted, never past the rows it wrote.
#[inline]
pub fn ln_lane_cursor_next(cursor: u64, emitted: u64, rows: u64) -> u64 {
    (cursor).checked_add((emitted).min(rows)).expect("a number past 64 bits")
}

/// The recurrent-state buffer (0 or 1) a lane's next step reads, after a step that read `p`: the
/// one that step wrote.
#[inline]
pub fn ln_lane_parity_next(p: u64) -> u64 {
    (1_u64).saturating_sub(p)
}

/// What a lane session's driver does once the engine stopped serving: wait for the card's next
/// turn (the session handed it back), fail the requests still queued (the engine stopped before its
/// feed ended the session), or stop (the feed ended the session: nothing is queued).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SessionAfter {
    SaAgain,
    SaFail,
    SaDone,
}

#[inline]
pub fn ln_session_after_open(ok: bool, yielded: bool) -> SessionAfter {
    match ok {
        true => match yielded {
        true => SessionAfter::SaAgain,
        false => SessionAfter::SaFail,
    },
        false => SessionAfter::SaFail,
    }
}

/// `ok`: the engine served without an error; `yielded`: the feed handed the card back; `ended`:
/// the feed ended the session (it cleared the session's flag under the queue's lock, so a new
/// arrival may already have started the next one: this driver only stops).
#[inline]
pub fn ln_session_after(ok: bool, yielded: bool, ended: bool) -> SessionAfter {
    match ended {
        true => SessionAfter::SaDone,
        false => ln_session_after_open(ok, yielded),
    }
}

#[inline]
pub fn ln_sa_done(a: SessionAfter) -> bool {
    match a {
        SessionAfter::SaAgain => false,
        SessionAfter::SaFail => false,
        SessionAfter::SaDone => true,
    }
}

/// What a running lane session does next.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SessionMove {
    SmEnd,
    SmYield,
    SmWait,
    SmAdmit,
}

#[inline]
pub fn ln_session_move(ends: bool, yields: bool, admits: bool, waiting: bool) -> SessionMove {
    match ends {
        true => SessionMove::SmEnd,
        false => match yields {
        true => SessionMove::SmYield,
        false => match admits {
        true => match waiting {
        true => SessionMove::SmAdmit,
        false => SessionMove::SmWait,
    },
        false => SessionMove::SmWait,
    },
    },
    }
}

/// What a lane session does next, with no lane busy (`idle`) or not, a request `waiting` or not,
/// and its next admission `blocked` (it would pass over a due waiter for the card) or not: end,
/// hand the card's turn back, wait for its lanes, or admit the next request.
#[inline]
pub fn ln_session_next(idle: bool, waiting: bool, blocked: bool) -> SessionMove {
    ln_session_move(ln_session_ends(idle, waiting), ln_session_yields(idle, blocked), ln_session_admits(blocked), waiting)
}

#[inline]
pub fn ln_sm_ends(m: SessionMove) -> bool {
    match m {
        SessionMove::SmEnd => true,
        SessionMove::SmYield => false,
        SessionMove::SmWait => false,
        SessionMove::SmAdmit => false,
    }
}

#[inline]
pub fn ln_sm_yields(m: SessionMove) -> bool {
    match m {
        SessionMove::SmEnd => false,
        SessionMove::SmYield => true,
        SessionMove::SmWait => false,
        SessionMove::SmAdmit => false,
    }
}

#[inline]
pub fn ln_sm_waits(m: SessionMove) -> bool {
    match m {
        SessionMove::SmEnd => false,
        SessionMove::SmYield => false,
        SessionMove::SmWait => true,
        SessionMove::SmAdmit => false,
    }
}

#[inline]
pub fn ln_sm_admits(m: SessionMove) -> bool {
    match m {
        SessionMove::SmEnd => false,
        SessionMove::SmYield => false,
        SessionMove::SmWait => false,
        SessionMove::SmAdmit => true,
    }
}

/// Is free lane `a` a better place for a request than free lane `b`? `ra`: the prompt rows lane
/// `a` would take over (resume); `la`: the rows of its held prompt the request would destroy
/// (held but not shared: the conversation it holds loses them); `ca`: the rows its held prompt
/// shares with the request; `sa`: when a request was last admitted to it. The larger net of rows taken over and
/// rows kept wins (`ra + lb` against `rb + la`); between equals, more shared rows (a conversation
/// stays in its lane); then the lane used longest ago.
#[inline]
pub fn ln_route_better(ra: u64, la: u64, ca: u64, sa: u64, rb: u64, lb: u64, cb: u64, sb: u64) -> bool {
    (((((lb).checked_add(ra).expect("a number past 64 bits")) > ((la).checked_add(rb).expect("a number past 64 bits")))) || ((((((lb).checked_add(ra).expect("a number past 64 bits")) == ((la).checked_add(rb).expect("a number past 64 bits")))) && (((((ca) > (cb))) || (((((ca) == (cb))) && (((sa) < (sb))))))))))
}

/// The routing clock after an admission at clock `c`: the admitted lane is stamped with it (when a
/// request was last admitted to it, which routing reads: the lane used longest ago goes first).
#[inline]
pub fn ln_admit_clock(c: u64) -> u64 {
    (1_u64).checked_add(c).expect("a number past 64 bits")
}

/// Rows of a lane's held prompt (`held`) that a request sharing `shared` of them destroys.
#[inline]
pub fn ln_route_loss(held: u64, shared: u64) -> u64 {
    (held).saturating_sub(shared)
}

/// Bytes of `n` lanes of `lane_bytes` each beside `shared` bytes every lane uses.
#[inline]
pub fn ln_plan_bytes(n: u64, lane_bytes: u64, shared: u64) -> u64 {
    (shared).checked_add((n).checked_mul(lane_bytes).expect("a number past 64 bits")).expect("a number past 64 bits")
}

#[inline]
pub fn ln_plan_fits(n: u64, lane_bytes: u64, shared: u64, usable: u64) -> bool {
    // TODO(proof #1217): it says yes exactly when shared + n * lane_bytes is at most what is usable.
    #[cfg(feature = "rattle")]
    return crate::with_rattle::ln_plan_fits(n, lane_bytes, shared, usable);
    #[cfg(not(feature = "rattle"))]
    ln_plan_fits_in_rust(n, lane_bytes, shared, usable)
}

/// `ln_plan_fits` in Rust alone: what it asks where `crate::with_rattle` lets Rattle answer too.
#[doc(hidden)]
#[inline]
pub fn ln_plan_fits_in_rust(n: u64, lane_bytes: u64, shared: u64, usable: u64) -> bool {
    ((ln_plan_bytes(n, lane_bytes, shared)) <= (usable))
}

/// Bytes of the lanes' own caches in the device plan: `n` lanes of `kv` bytes (K/V caches and
/// recurrent state), and `spec` bytes of speculative step buffers for every lane but the first
/// (the first lane's are the speculative runtime's own, planned with it).
#[inline]
pub fn ln_lane_arena_bytes(kv: u64, spec: u64, n: u64) -> u64 {
    ((n).checked_mul(kv).expect("a number past 64 bits")).checked_add(((n).saturating_sub(1_u64)).checked_mul(spec).expect("a number past 64 bits")).expect("a number past 64 bits")
}

/// Bytes of the lanes' kept prefix positions: `n` lanes of `per_lane` positions of `slot` bytes.
#[inline]
pub fn ln_lane_pfx_bytes(per_lane: u64, slot: u64, n: u64) -> u64 {
    (n).checked_mul((per_lane).checked_mul(slot).expect("a number past 64 bits")).expect("a number past 64 bits")
}

/// Kept prefix positions a load asks the plan for: `wanted` in each of `n` lanes.
#[inline]
pub fn ln_lane_pfx_ask(wanted: u64, n: u64) -> u64 {
    (n).checked_mul(wanted).expect("a number past 64 bits")
}

/// Allocation unit (bytes) of the activation arena (`engine/qwen3.rs::suballoc`).
#[inline]
pub fn ln_arena_unit() -> u64 {
    256_u64
}

/// Bytes the activation arena gives one buffer of the batched steps (`bytes`): at least one arena
/// unit, rounded up to a multiple of it.
#[inline]
pub fn ln_lane_buf_bytes(bytes: u64) -> u64 {
    align_up((bytes).max(ln_arena_unit()), ln_arena_unit())
}

/// The total of the batched steps' buffers so far (`acc`), with one more buffer of `bytes`.
#[inline]
pub fn ln_lane_bufs_add(acc: u64, bytes: u64) -> u64 {
    (acc).checked_add(ln_lane_buf_bytes(bytes)).expect("a number past 64 bits")
}

/// Bytes of the batched steps' io scalars: `count` buffers of `each` bytes, each as the arena
/// allocates it.
#[inline]
pub fn ln_lane_io_bytes(count: u64, each: u64) -> u64 {
    (count).checked_mul(ln_lane_buf_bytes(each)).expect("a number past 64 bits")
}

/// The device arena of the lanes' caches and state (`arena`) and their kept positions (`pfx`).
#[inline]
pub fn ln_kv_arena_total(arena: u64, pfx: u64) -> u64 {
    (arena).checked_add(pfx).expect("a number past 64 bits")
}

/// May an engine with `lanes` lanes have the host-RAM tier of prefix reuse? Only one lane, unless
/// the tier keeps one prefix cache per lane (`per_lane`).
#[inline]
pub fn ln_host_tier_ok(lanes: u64, per_lane: bool) -> bool {
    ((((lanes) <= (1_u64))) || (per_lane))
}

/// The shared part of a device plan of `total` bytes holding `n` lanes of `lane_bytes`: what the
/// lane plan check is given beside the lanes.
#[inline]
pub fn ln_plan_shared(total: u64, n: u64, lane_bytes: u64) -> u64 {
    (total).saturating_sub((n).checked_mul(lane_bytes).expect("a number past 64 bits"))
}

/// Lanes of `lane_bytes` that fit beside `shared` bytes in `usable` bytes (the refusal says it).
#[inline]
pub fn ln_lanes_fit(lane_bytes: u64, shared: u64, usable: u64) -> u64 {
    // TODO(proof #1217): the lanes it counts fit beside what they share, and one more would not.
    #[cfg(feature = "rattle")]
    return crate::with_rattle::ln_lanes_fit(lane_bytes, shared, usable);
    #[cfg(not(feature = "rattle"))]
    ln_lanes_fit_in_rust(lane_bytes, shared, usable)
}

/// `ln_lanes_fit` in Rust alone: what it asks where `crate::with_rattle` lets Rattle answer too.
#[doc(hidden)]
#[inline]
pub fn ln_lanes_fit_in_rust(lane_bytes: u64, shared: u64, usable: u64) -> u64 {
    { let __a = (usable).saturating_sub(shared); let __b = lane_bytes; if __b == 0_u64 { 0_u64 } else { __a / __b } }
}

#[inline]
pub fn ln_fit_extra_go(fits1: bool, step: u64, rem: u64) -> u64 {
    match fits1 {
        false => 0_u64,
        true => (1_u64).checked_add({ let __a = rem; let __b = step; if __b == 0_u64 { 0_u64 } else { __a / __b } }).expect("a number past 64 bits"),
    }
}

#[inline]
pub fn ln_fit_extra_core(lane_bytes: u64, extra_per_lane: u64, shared: u64, usable: u64) -> u64 {
    ln_fit_extra_go((((shared).checked_add(lane_bytes).expect("a number past 64 bits")) <= (usable)), (lane_bytes).checked_add(extra_per_lane).expect("a number past 64 bits"), (usable).saturating_sub((shared).checked_add(lane_bytes).expect("a number past 64 bits")))
}

/// Maximum lanes of `lane_bytes` (plus `extra_per_lane` on each lane past lane 0 whenever
/// `ln_use_per_lane_rope(n, min_lanes, has_vision, has_rope)` holds) that fit beside `shared`
/// bytes (the n-lane shared part excluding per-lane extra bytes) in `usable` bytes.
#[inline]
pub fn ln_lanes_fit_with_extra(lane_bytes: u64, extra_per_lane: u64, shared: u64, usable: u64, min_lanes: u64, has_vision: bool, has_rope: bool) -> u64 {
    {
        let plain = ln_lanes_fit_in_rust(lane_bytes, shared, usable);
        {
        let thresh = (2_u64).max(min_lanes);
        {
        let extra = ln_fit_extra_core(lane_bytes, extra_per_lane, shared, usable);
        {
        let below = (plain.clone()).min((thresh).saturating_sub(1_u64));
        if ((has_vision) && (has_rope)) { if ((extra.clone()) >= (thresh)) { extra.clone() } else { below } } else { plain.clone() }
    }
    }
    }
    }
}

/// Kept prefix positions per lane when `granted` fit for all `n` lanes: the same count each.
#[inline]
pub fn ln_prefix_per_lane(granted: u64, n: u64) -> u64 {
    { let __a = granted; let __b = n; if __b == 0_u64 { 0_u64 } else { __a / __b } }
}

/// What a refused plan lacks (0 for a plan that fits).
#[inline]
pub fn ln_plan_shortfall(n: u64, lane_bytes: u64, shared: u64, usable: u64) -> u64 {
    (ln_plan_bytes(n, lane_bytes, shared)).saturating_sub(usable)
}

/// Chunks that hold rows [0, cursor + rows): at least one.
#[inline]
pub fn ln_slot_chunks(cursor: u64, rows: u64, chunk: u64) -> u64 {
    (1_u64).max({ let __a = ((cursor).checked_add(rows).expect("a number past 64 bits")).checked_add((chunk).saturating_sub(1_u64)).expect("a number past 64 bits"); let __b = chunk; if __b == 0_u64 { 0_u64 } else { __a / __b } })
}

/// The chunks a step covers after one more slot is folded in (start from 0).
#[inline]
pub fn ln_batch_chunks(acc: u64, cursor: u64, rows: u64, chunk: u64) -> u64 {
    (acc).max(ln_slot_chunks(cursor, rows, chunk))
}

/// The smallest power of two at least `n`, searched from `p` by doubling at most `fuel` times
/// (`done`: `p` is already at least `n`).
#[inline]
pub fn ln_pow2_up(fuel: u64, done: bool, p: u64, n: u64) -> u64 {
    match fuel {
        0_u64 => p,
        __rb_n0 @ 1_u64..=u64::MAX => { let f = __rb_n0 - 1_u64; match done {
        true => p,
        false => ln_pow2_up(f, (((p).checked_add(p).expect("a number past 64 bits")) >= (n)), (p).checked_add(p).expect("a number past 64 bits"), n),
    } },
    }
}

/// The chunks a batched step covers when its slots need `need`: rounded up to a power of two, so
/// one recipe serves every count up to it (a slot's chunks past its cursor are fully masked), and
/// never past the lane's own `lane_chunks`.
#[inline]
pub fn ln_step_chunks(need: u64, lane_chunks: u64) -> u64 {
    (lane_chunks).min((need).max(ln_pow2_up(need, ((1_u64) >= (need)), 1_u64, need)))
}

/// May a slot run in a step over `nch` chunks? Its rows inside the chunks, the chunks inside its lane.
#[inline]
pub fn ln_slot_fits(cursor: u64, rows: u64, nch: u64, chunk: u64, lane_chunks: u64) -> bool {
    ((((nch) <= (lane_chunks))) && ((((cursor).checked_add(rows).expect("a number past 64 bits")) <= ((nch).checked_mul(chunk).expect("a number past 64 bits")))))
}

/// How a model decodes: plainly, with a DSpine drafter, with another drafter that has batched
/// speculative steps (DFlash2, an MTP chain), or with one that has none.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LaneDrafter {
    LdNone,
    LdDSpine,
    LdBatched,
    LdOther,
}

/// Which kinds of decode have batched steps for several lanes: plain decode, DSpine, and the other
/// drafters with batched steps.
#[inline]
pub fn ln_drafter_ok(d: LaneDrafter) -> bool {
    match d {
        LaneDrafter::LdNone => true,
        LaneDrafter::LdDSpine => true,
        LaneDrafter::LdBatched => true,
        LaneDrafter::LdOther => false,
    }
}

/// Does a speculative lane whose next row is `cursor` take the batched step of `rows` rows, in a
/// context of `max_ctx` rows? Otherwise it takes single-row steps, which draft nothing, to the
/// end of its request (as a single stream does near the end of its context).
#[inline]
pub fn ln_spec_batched(cursor: u64, rows: u64, max_ctx: u64) -> bool {
    (((cursor).checked_add(rows).expect("a number past 64 bits")) <= (max_ctx))
}

/// Of two draft widths asked for, the one lanes step at (every lane verifies the same rows in a
/// launch, and the state rings are sized for it); folded over every width asked for.
#[inline]
pub fn ln_lane_width_pick(a: u64, b: u64) -> u64 {
    (a).min(b)
}

/// The kind of drafter the lane rule judges, for a load with a drafter (`has`) or not, a DSpine
/// drafter (`dspine`) or another, whose verify rows are in a form the batched speculative steps are
/// built for (`batched_form`: today the checkpointed and the replayed DeltaNet verify rows) or not.
#[inline]
pub fn ln_lane_drafter_of(has: bool, dspine: bool, batched_form: bool) -> LaneDrafter {
    match has {
        false => LaneDrafter::LdNone,
        true => match dspine {
        true => match batched_form {
        true => LaneDrafter::LdDSpine,
        false => LaneDrafter::LdOther,
    },
        false => LaneDrafter::LdOther,
    },
    }
}

/// The drafter of a load.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DraftKind {
    DkDSpine,
    DkDFlash2,
    DkMtp,
    DkOther,
}

/// A drafter with batched steps, by whether its verify rows are in a form those are built for.
#[inline]
pub fn ln_lane_batched(batched_form: bool) -> LaneDrafter {
    match batched_form {
        true => LaneDrafter::LdBatched,
        false => ln_lane_drafter_of(true, false, false),
    }
}

/// The kind of drafter the lane rule judges, by the load's drafter: DFlash2 or an MTP chain
/// with verify rows in a form the batched steps are built for, else as `ln_lane_drafter_of` judges it.
#[inline]
pub fn ln_lane_kind(has: bool, k: DraftKind, batched_form: bool) -> LaneDrafter {
    match has {
        false => LaneDrafter::LdNone,
        true => match k {
        DraftKind::DkDSpine => ln_lane_drafter_of(true, true, batched_form),
        DraftKind::DkDFlash2 => ln_lane_batched(batched_form),
        DraftKind::DkMtp => ln_lane_batched(batched_form),
        DraftKind::DkOther => ln_lane_drafter_of(true, false, batched_form),
    },
    }
}

#[inline]
pub fn ln_ld_is_none(d: LaneDrafter) -> bool {
    match d {
        LaneDrafter::LdNone => true,
        LaneDrafter::LdDSpine => false,
        LaneDrafter::LdBatched => false,
        LaneDrafter::LdOther => false,
    }
}

#[inline]
pub fn ln_ld_is_dspine(d: LaneDrafter) -> bool {
    match d {
        LaneDrafter::LdNone => false,
        LaneDrafter::LdDSpine => true,
        LaneDrafter::LdBatched => false,
        LaneDrafter::LdOther => false,
    }
}

#[inline]
pub fn ln_dk_is_dspine(k: DraftKind) -> bool {
    match k {
        DraftKind::DkDSpine => true,
        DraftKind::DkDFlash2 => false,
        DraftKind::DkMtp => false,
        DraftKind::DkOther => false,
    }
}

/// The drafters whose batched speculative steps the engine builds.
#[inline]
pub fn ln_dk_has_batched(k: DraftKind) -> bool {
    match k {
        DraftKind::DkDSpine => true,
        DraftKind::DkDFlash2 => true,
        DraftKind::DkMtp => true,
        DraftKind::DkOther => false,
    }
}

/// The drafters whose batched steps a mixture-of-experts load runs (none, an MTP chain, or DFlash2).
#[inline]
pub fn ln_moe_drafter_ok(d: LaneDrafter) -> bool {
    match d {
        LaneDrafter::LdNone => true,
        LaneDrafter::LdDSpine => false,
        LaneDrafter::LdBatched => true,
        LaneDrafter::LdOther => false,
    }
}

/// May the experts of a load be read by a batched step? Not when they are kept behind an expert
/// cache (`cached`), unless that cache serves batched steps (`cache_batches`).
#[inline]
pub fn ln_experts_batch(cached: bool, cache_batches: bool) -> bool {
    (((!(cached))) || (cache_batches))
}

/// Are the batched steps of this load's engine ones it may run? A dense model's always; a
/// mixture-of-experts model's when they were asked for, its experts may be read by a batched step
/// (uncached or held on-card without host slots), and its drafter is one they run with (regardless of
/// whether the experts run routed or dense-masked).
#[inline]
pub fn ln_moe_lanes_ok(is_moe: bool, asked: bool, routed: bool, cached: bool, cache_batches: bool, d: LaneDrafter) -> bool {
    match is_moe {
        false => true,
        true => ((ln_experts_batch(cached, cache_batches)) && (((asked) && (ln_moe_drafter_ok(d))))),
    }
}

/// Does a load get lanes? Its engine has batched steps (`engine_ok`), its drafter has, and it is
/// not a calibration load (which runs one request at a time).
#[inline]
pub fn ln_lanes_ok(engine_ok: bool, d: LaneDrafter, calibrating: bool) -> bool {
    ((engine_ok) && (((ln_drafter_ok(d)) && ((!(calibrating))))))
}

/// Lanes a model is served with: the lanes asked for (at least one, at most `max`, the most the
/// batched step graphs are built for) when its engine and its drafter have batched steps,
/// otherwise one.
#[inline]
pub fn ln_served_lanes(requested: u64, max: u64, ok: bool) -> u64 {
    match ok {
        true => ((1_u64).max(max)).min((1_u64).max(requested)),
        false => 1_u64,
    }
}

/// The widest of two draft widths asked for (folded over every width asked for).
#[inline]
pub fn ln_lane_width_wide(a: u64, b: u64) -> u64 {
    (a).max(b)
}

/// The verify rows a lane's state rings and step buffers hold: the wide rows when the verify rows
/// keep no per-row state copies (`replay`: the rings hold the rows' updates, not states), else the
/// narrow rows.
#[inline]
pub fn ln_lane_ring_rows(narrow: u64, wide: u64, replay: bool) -> u64 {
    match replay {
        true => wide,
        false => narrow,
    }
}

/// Does a lane go wide in its next step? It expects `gain` more tokens (in thousandths) from the
/// wide step; the step costs `delta` more (microseconds) and the batch expects `total` tokens in
/// `step` microseconds: wide when `gain / delta` beats the batch's `total / step`
/// (cross-multiplied, so a lane that expects nothing more never goes wide).
#[inline]
pub fn ln_lane_goes_wide(gain: u64, delta: u64, total: u64, step: u64) -> Option<bool> {
    Some((((gain).checked_mul(step)?) > ((delta).checked_mul(total)?)))
}

/// The rows of a lane's next batched step once it is known whether it goes wide (`go`) and whether
/// its wide rows fit its state rings (`in_ring`) and its context (`in_ctx`).
#[inline]
pub fn ln_step_rows_of(go: bool, in_ring: bool, in_ctx: bool, narrow: u64, wide: u64) -> u64 {
    match go {
        false => narrow,
        true => match in_ring {
        false => narrow,
        true => match in_ctx {
        false => narrow,
        true => wide,
    },
    },
    }
}

/// The rows a speculative lane verifies in its next batched step: the wide rows when it goes wide
/// (`go`) and they fit its `ring` slots and its context (`cursor + wide <= max_ctx`), else the
/// narrow rows.
#[inline]
pub fn ln_lane_step_rows(go: bool, narrow: u64, wide: u64, ring: u64, cursor: u64, max_ctx: u64) -> u64 {
    ln_step_rows_of(go, ((wide) <= (ring)), (((cursor).checked_add(wide).expect("a number past 64 bits")) <= (max_ctx)), narrow, wide)
}

#[inline]
pub fn ln_wide_held_of(fits: bool, narrow: u64, wide: u64) -> u64 {
    match fits {
        true => wide,
        false => narrow,
    }
}

/// The widest draft width a lane may verify at, of the narrow and wide widths asked, when its state
/// rings hold `ring` rows: the wide width when its rows (`wide + 1`) fit them, else the narrow one.
#[inline]
pub fn ln_lane_wide_held(narrow: u64, wide: u64, ring: u64) -> u64 {
    ln_wide_held_of((((wide).checked_add(1_u64).expect("a number past 64 bits")) <= (ring)), narrow, wide)
}

/// May the next step of a group of speculative lanes be queued ahead of the step in flight? Only
/// while no request waits for a lane (`waiting`), when the group is every decoding lane and its
/// lanes are the step in flight's (`same`), and when every lane's next rows fit its context at the
/// furthest cursor the step in flight can leave it at (`fits`).
#[inline]
pub fn ln_queue_ahead(waiting: bool, same: bool, fits: bool) -> bool {
    (((!(waiting))) && (((same) && (fits))))
}

/// Does the step queued ahead land before the lanes are released (rather than run on)? When the
/// request of one of its lanes ended in the step before it (`ended`).
#[inline]
pub fn ln_ahead_lands(ended: bool) -> bool {
    match ended {
        true => true,
        false => false,
    }
}

/// The forms of a speculative step's DeltaNet verify rows: a state copy per row (checkpoint), the
/// rows' updates replayed onto the start state (replay), or the opt-in MME form, which may leave
/// the K=0 stream at a near-tie.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum VerifyForm {
    VfCheckpoint,
    VfReplay,
    VfMme,
}

#[inline]
pub fn ln_vf_is_mme(f: VerifyForm) -> bool {
    match f {
        VerifyForm::VfCheckpoint => false,
        VerifyForm::VfReplay => false,
        VerifyForm::VfMme => true,
    }
}

#[inline]
pub fn ln_verify_pick(asked: bool, many: bool, form: VerifyForm) -> VerifyForm {
    match asked {
        true => form,
        false => match many {
        true => VerifyForm::VfReplay,
        false => form,
    },
    }
}

/// The form of a load's verify rows: the one asked for (`asked`: `form` was named), else for a
/// load of several lanes (`lanes`) the replay form (its rings keep the rows' updates instead of a
/// state per row: less memory, and room for a width of its own per lane), else the default `form`.
#[inline]
pub fn ln_lane_verify(asked: bool, form: VerifyForm, lanes: u64) -> VerifyForm {
    ln_verify_pick(asked, ((lanes) > (1_u64)), form)
}

/// Does a slot of `w` rows open a new call, after the open call took `acc` rows?
#[inline]
pub fn ln_post_call_opens(acc: u64, w: u64, limit: u64) -> bool {
    (((acc).checked_add(w).expect("a number past 64 bits")) > (limit))
}

#[inline]
pub fn ln_post_call_rows_of(opens: bool, acc: u64, w: u64) -> u64 {
    match opens {
        true => w,
        false => (acc).checked_add(w).expect("a number past 64 bits"),
    }
}

/// The rows of the call a slot of `w` rows lands in, after the open call took `acc`.
#[inline]
pub fn ln_post_call_rows(acc: u64, w: u64, limit: u64) -> u64 {
    ln_post_call_rows_of(ln_post_call_opens(acc, w, limit), acc, w)
}

/// Does a launch with `wide` wide slots measure the narrow step of its shape?
#[inline]
pub fn ln_cost_measures_narrow(wide: u64) -> bool {
    ((wide) == (0_u64))
}

/// Does a launch with `wide` wide slots measure a wide slot's extra time (`narrow_known`: the
/// narrow step of its shape was measured)?
#[inline]
pub fn ln_cost_measures_extra(narrow_known: bool, wide: u64) -> bool {
    ((narrow_known) && (((wide) > (0_u64))))
}

/// The distance between slot counts `b` and `c`.
#[inline]
pub fn ln_cost_dist(b: u64, c: u64) -> u64 {
    ((b).saturating_sub(c)).checked_add((c).saturating_sub(b)).expect("a number past 64 bits")
}

#[inline]
pub fn ln_cost_takes_of(own_best: bool, own_c: bool, nearer: bool) -> bool {
    match own_best {
        true => false,
        false => match own_c {
        true => true,
        false => nearer,
    },
    }
}

/// Does the measured extra time of `c` slots replace the one of `best` slots, chosen so far, as
/// the estimate for `b` slots?
#[inline]
pub fn ln_cost_takes(b: u64, c: u64, best: u64) -> bool {
    ln_cost_takes_of(((best) == (b)), ((c) == (b)), ((ln_cost_dist(b, c)) < (ln_cost_dist(b, best))))
}

/// May a lane trust its record of an entry it recorded at write count `mine`, now at `now`?
#[inline]
pub fn ln_tier_record_trusted(mine: u64, now: u64) -> bool {
    ((mine) == (now))
}

/// The write count of an entry after one more write into it, from its count `now`.
#[inline]
pub fn ln_tier_write_count(now: u64) -> u64 {
    (1_u64).checked_add(now).expect("a number past 64 bits")
}

/// Is an extra-time estimate measured in launch `at` kept at launch `now`, when estimates stand
/// `limit` launches without being measured again?
#[inline]
pub fn ln_cost_kept(now: u64, at: u64, limit: u64) -> bool {
    (((now).saturating_sub(at)) < (limit))
}

/// The width model's launch count after one more launch, from `now` (the clock estimates are
/// stamped with).
#[inline]
pub fn ln_cost_clock_next(now: u64) -> Option<u64> {
    Some((now).checked_add(1_u64)?)
}

/// The extra time of a lane's wide step (microseconds), or not known.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum WideCost {
    WcKnown(u64),
    WcUnknown,
}

#[inline]
pub fn ln_wide_cost_of(grows: bool, known: bool, extra: u64, chunk: u64) -> WideCost {
    match grows {
        false => WideCost::WcKnown(extra),
        true => match known {
        true => WideCost::WcKnown((extra).checked_add(chunk).expect("a number past 64 bits")),
        false => WideCost::WcUnknown,
    },
    }
}

#[inline]
fn ln_wide_cost_of_or_none(grows: bool, known: bool, extra: u64, chunk: u64) -> Option<WideCost> {
    Some(match grows {
        false => WideCost::WcKnown(extra),
        true => match known {
        true => WideCost::WcKnown((extra).checked_add(chunk)?),
        false => WideCost::WcUnknown,
    },
    })
}

/// The extra time of a lane's wide step: its wide slot's `extra` time and, when its wide rows take
/// the step from the `narrow` chunk count of the narrow step to `wide` chunks, the extra time of
/// those chunks (`chunk`, when `known`: the narrow step at `wide` chunks was measured).
#[inline]
pub fn ln_wide_cost(extra: u64, narrow: u64, wide: u64, known: bool, chunk: u64) -> Option<WideCost> {
    Some(ln_wide_cost_of_or_none(((wide) > (narrow)), known, extra, chunk)?)
}

/// Does a lane go wide in its next step, at the extra time `cost` of its wide step (the comparison
/// of `ln_lane_goes_wide`)? Never at a cost the model does not know.
#[inline]
pub fn ln_lane_goes_wide_at(gain: u64, cost: WideCost, total: u64, step: u64) -> Option<bool> {
    Some(match cost {
        WideCost::WcKnown(us) => ln_lane_goes_wide(gain, us, total, step)?,
        WideCost::WcUnknown => false,
    })
}

/// Does `cost` count at least `us` microseconds? (A cost the model does not know is never counted
/// as less: no lane goes wide at it.)
#[inline]
pub fn ln_wide_cost_covers(cost: WideCost, us: u64) -> bool {
    match cost {
        WideCost::WcKnown(x) => ((us) <= (x)),
        WideCost::WcUnknown => true,
    }
}

/// Does the command line accept a count of `n` lanes, of at most `max`?
#[inline]
pub fn ln_lanes_arg_ok(n: u64, max: u64) -> bool {
    ((((n) > (0_u64))) && (((n) <= (max))))
}

/// Does the command line accept `n` kept prefix positions, of at most `max`?
#[inline]
pub fn ln_prefix_arg_ok(n: u64, max: u64) -> bool {
    ((n) <= (max))
}

#[inline]
pub fn ln_step_drafted(rows: u64) -> u64 {
    (rows).saturating_sub(1_u64)
}

/// The drafts a step of `rows` verify rows kept, when it emitted `emitted` tokens.
#[inline]
pub fn ln_step_kept(rows: u64, emitted: u64) -> u64 {
    ((emitted).saturating_sub(1_u64)).min((rows).saturating_sub(1_u64))
}

/// Does lane `src` (in state `s`), whose prefill of this prompt would resume at `offer`, give a
/// request more than the `have` rows it takes over already? A lane whose prefill is running is
/// never copied from (its kept positions are being written).
#[inline]
pub fn ln_fork_takes(s: LaneState, have: u64, offer: u64) -> bool {
    match s {
        LaneState::LnPrefill => false,
        _ => ((offer) > (have)),
    }
}

/// The whole tiles of `tile` rows a fork of `rows` rows copies.
#[inline]
pub fn ln_fork_tiles(rows: u64, tile: u64) -> u64 {
    { let __a = rows; let __b = tile; if __b == 0_u64 { 0_u64 } else { __a / __b } }
}

/// May lane `src` be the one a request on lane `dst` takes the start of its prompt from? `same`:
/// `src` is `dst` itself; `s`: the state of `src`; `have`: the rows the request takes over already
/// (by itself, or from a lane looked at before); `offer`: where the table of `src` would resume the
/// prompt; `held`: the rows of the prompt `src` holds the tokens of; `kept`: `src` keeps the
/// recurrent state at the end of the whole tiles `offer` covers (`ln_fork_tiles`). A lane is never
/// its own source (its table may describe rows the request's reset just zeroed), and a source holds
/// the tokens and the state of every row it gives.
#[inline]
pub fn ln_fork_source(same: bool, s: LaneState, have: u64, offer: u64, tile: u64, held: u64, kept: bool) -> bool {
    match same {
        true => false,
        false => match kept {
        false => false,
        true => ((ln_fork_takes(s, have, offer)) && (((pc_boundary(ln_fork_tiles(offer, tile), tile)) <= (held)))),
    },
    }
}

/// The fork decision the caller calls: lane `src` may be the source (`ln_fork_source`), and the
/// copy is at least `min_tiles` whole tiles (`ln_fork_tiles`). `min_tiles` is the caller's
/// profitability threshold: a copy of fewer tiles is left to the prefill, which gives the same
/// stream (the prefix-reuse rule), so the threshold changes speed only.
#[inline]
pub fn ln_fork_pick(same: bool, s: LaneState, have: u64, offer: u64, tile: u64, held: u64, kept: bool, min_tiles: u64) -> bool {
    ((ln_fork_source(same, s, have, offer, tile, held, kept)) && (((ln_fork_tiles(offer, tile)) >= (min_tiles))))
}

/// Where a slot's rows end in the packed tensor: they start at `start` and there are `rows`. The
/// packed tensor of several slots ends where its last slot does.
#[inline]
pub fn ln_pack_end(start: u64, rows: u64) -> u64 {
    (start).checked_add(rows).expect("a number past 64 bits")
}

/// Does a request carrying `has_images` need exclusive access across the engine's lanes when the
/// engine's vision path `shares_decode_rope`? Only image requests on shared-RoPE engines run alone.
#[inline]
pub fn ln_vision_exclusive(has_images: bool, shares_decode_rope: bool) -> bool {
    ((has_images) && (shares_decode_rope))
}

/// Whether a model's vision path shares mutable decode RoPE tables across lanes:
/// true whenever a vision tower is loaded (`has_vision`) without private per-lane RoPE (`per_lane_rope`).
#[inline]
pub fn ln_vision_shares_rope(has_vision: bool, per_lane_rope: bool) -> bool {
    ((has_vision) && ((!(per_lane_rope))))
}

/// Extra HBM bytes allocated for per-lane decoder M-RoPE tables (`rope_c` and `rope_s`, each
/// rounded up to the arena unit) across extra lanes `1..n` when `has_vision` is true.
#[inline]
pub fn ln_lane_rope_bytes(has_vision: bool, table_bytes: u64, n: u64) -> u64 {
    match has_vision {
        true => ((n).saturating_sub(1_u64)).checked_mul((2_u64).checked_mul(ln_lane_buf_bytes(table_bytes)).expect("a number past 64 bits")).expect("a number past 64 bits"),
        false => 0_u64,
    }
}

/// Whether multi-lane decode gives each lane its own decoder M-RoPE tables (`s{j}_rope_c` /
/// `s{j}_rope_s`): enabled only when running multiple lanes with `n >= min_lanes`, with vision, and
/// when the model uses a decoder `rope_c` table.
#[inline]
pub fn ln_use_per_lane_rope(n: u64, min_lanes: u64, has_vision: bool, has_rope: bool) -> bool {
    ((((n) > (1_u64))) && (((((n) >= (min_lanes))) && (((has_vision) && (has_rope))))))
}

/// Whether a batched K=0 decode slot requires D2H logits readout on the host
/// (either because penalties/logit_bias/grammar pick the token on host, or
/// because the client requested per-token log-probabilities).
#[inline]
pub fn ln_slot_needs_host_pick(penalised: bool, want_logprobs: bool) -> bool {
    ((penalised) || (want_logprobs))
}

/// Whether a lane slot runs a speculative verify step (`True`) or batched K=0 (`False`).
/// A `host_picked` slot (penalties, logit_bias, or grammar) never runs speculative verify.
#[inline]
pub fn ln_slot_uses_spec(drafter_loaded: bool, host_picked: bool, spec_sampled_ok: bool, sampled: bool, want_logprobs: bool, spec_logprobs_ok: bool) -> bool {
    ((drafter_loaded) && ((((!(host_picked))) && ((((((!(sampled))) || (spec_sampled_ok))) && ((((!(want_logprobs))) || (spec_logprobs_ok))))))))
}

/// Whether a request runs its engine's drafter: the engine has one loaded and switched on
/// (`drafter_on`), and the request did not ask to run without speculation (`spec_off`, the
/// `gaudium_method: "0"` opt-out). An opted-out request decodes on the plain `K = 0` path, the
/// exactness reference of every speculative one.
#[inline]
pub fn spec_request_runs_drafter(drafter_on: bool, spec_off: bool) -> bool {
    ((drafter_on) && ((!(spec_off))))
}

/// Whether a request's opt-out of speculation (`spec_off`) is admitted: with a drafter loaded
/// (`drafter_on`), only by an engine that can leave the drafter out of one request while the
/// requests beside it keep it (`per_request_ok`); without one, the request runs the plain decode
/// anyway. A request that does not opt out is never refused by this rule.
#[inline]
pub fn spec_off_admitted(drafter_on: bool, per_request_ok: bool, spec_off: bool) -> bool {
    (!(((spec_off) && (((drafter_on) && ((!(per_request_ok))))))))
}

/// Whether a lane slot runs a speculative verify step, for a request that may have opted out of
/// speculation (`spec_off`): `ln_slot_uses_spec` with the drafter counted only when the request
/// runs it (`spec_request_runs_drafter`).
#[inline]
pub fn ln_slot_uses_spec_req(spec_off: bool, drafter_loaded: bool, host_picked: bool, spec_sampled_ok: bool, sampled: bool, want_logprobs: bool, spec_logprobs_ok: bool) -> bool {
    ln_slot_uses_spec(spec_request_runs_drafter(drafter_loaded, spec_off), host_picked, spec_sampled_ok, sampled, want_logprobs, spec_logprobs_ok)
}

/// Shared activation buffer or workspace size covering two competing buffer or recipe sizes.
#[inline]
pub fn ln_shared_buf_bytes(a: u64, b: u64) -> u64 {
    (a).max(b)
}

/// Byte width of one BF16 column in persistent `logits` `{vocab, batch}`.
#[inline]
pub fn ln_logits_col_bytes(vocab: u64) -> Option<u64> {
    Some((vocab).checked_mul(2_u64)?)
}

/// Byte offset of batch column `slot` inside persistent BF16 `logits` `{vocab, batch}`.
#[inline]
pub fn ln_logits_col_offset(slot: u64, vocab: u64) -> Option<u64> {
    Some((slot).checked_mul(ln_logits_col_bytes(vocab)?)?)
}

/// Whether column `slot` lies within a `batch`-column persistent BF16 logits buffer of non-empty `vocab`.
#[inline]
pub fn ln_logits_col_fits(slot: u64, batch: u64, vocab: u64) -> bool {
    ((((slot) < (batch))) && (((vocab) > (0_u64))))
}

/// Whether a K=0 lane uses the on-card sampler rather than joining the greedy K=0 group or
/// picking tokens on the host (host-picked slots handle sampling, penalties, and grammar on host).
#[inline]
pub fn ln_k0_on_card_sampled(sampled: bool, host_picked: bool) -> bool {
    ((sampled) && ((!(host_picked))))
}

/// Whether a lane can serve a sampled request (`on_card_sampled` compiled in, or `host_picked` on host).
#[inline]
pub fn ln_k0_can_sample(on_card_sampled: bool, host_picked: bool) -> bool {
    ((on_card_sampled) || (host_picked))
}

/// Kind of error raised by one lane's prefill (`LnErrRequestLocal` for host-pick / grammar /
/// logit_bias rejections before any device drain error; `LnErrDevice` for HPU/DMA/recipe faults).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LnPrefillErr {
    LnErrRequestLocal,
    LnErrDevice,
}

/// Whether a prefill failure on one lane ends the whole lane session (`True`) or isolates to
/// failing and releasing only the offending lane (`False`). Only a request-local failure after
/// confirmed stream drain stays isolated; any device failure or failed drain ends the session.
#[inline]
pub fn ln_prefill_err_ends_session(kind: LnPrefillErr, drain_ok: bool) -> bool {
    match (kind, drain_ok) {
        (LnPrefillErr::LnErrRequestLocal, true) => false,
        (_, _) => true,
    }
}
