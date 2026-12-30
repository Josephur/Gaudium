//! Several requests in one engine: the life of a lane, routing, admission, step batches and what fits in memory.

use crate::{align_up, };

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
pub(crate) fn ln_session_admits(blocked: bool) -> bool {
    (!(blocked))
}

/// Does a session hand the card's turn back now, with no lane busy (`idle`), its next admission
/// being `blocked`? It waits for its next turn then, keeping its requests queued.
#[inline]
pub(crate) fn ln_session_yields(idle: bool, blocked: bool) -> bool {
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
pub(crate) fn ln_session_after_open(ok: bool, yielded: bool) -> SessionAfter {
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

/// What a running lane session does next.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SessionMove {
    SmEnd,
    SmYield,
    SmWait,
    SmAdmit,
}

#[inline]
pub(crate) fn ln_session_move(ends: bool, yields: bool, admits: bool, waiting: bool) -> SessionMove {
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

/// The smallest power of two at least `n`, searched from `p` by doubling at most `fuel` times
/// (`done`: `p` is already at least `n`).
#[inline]
pub(crate) fn ln_pow2_up(fuel: u64, done: bool, p: u64, n: u64) -> u64 {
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
pub(crate) fn ln_drafter_ok(d: LaneDrafter) -> bool {
    match d {
        LaneDrafter::LdNone => true,
        LaneDrafter::LdDSpine => true,
        LaneDrafter::LdBatched => true,
        LaneDrafter::LdOther => false,
    }
}

/// The kind of drafter the lane rule judges, for a load with a drafter (`has`) or not, a DSpine
/// drafter (`dspine`) or another, whose verify rows are in a form the batched speculative steps are
/// built for (`batched_form`: today the checkpointed and the replayed DeltaNet verify rows) or not.
#[inline]
pub(crate) fn ln_lane_drafter_of(has: bool, dspine: bool, batched_form: bool) -> LaneDrafter {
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
pub(crate) fn ln_lane_batched(batched_form: bool) -> LaneDrafter {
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
pub(crate) fn ln_ld_is_none(d: LaneDrafter) -> bool {
    match d {
        LaneDrafter::LdNone => true,
        LaneDrafter::LdDSpine => false,
        LaneDrafter::LdBatched => false,
        LaneDrafter::LdOther => false,
    }
}

/// The drafters whose batched steps a mixture-of-experts load runs (none, an MTP chain, or DFlash2).
#[inline]
pub(crate) fn ln_moe_drafter_ok(d: LaneDrafter) -> bool {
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
pub(crate) fn ln_experts_batch(cached: bool, cache_batches: bool) -> bool {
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
pub(crate) fn ln_verify_pick(asked: bool, many: bool, form: VerifyForm) -> VerifyForm {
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

/// Whether multi-lane decode gives each lane its own decoder M-RoPE tables (`s{j}_rope_c` /
/// `s{j}_rope_s`): enabled only when running multiple lanes with `n >= min_lanes`, with vision, and
/// when the model uses a decoder `rope_c` table.
#[inline]
pub fn ln_use_per_lane_rope(n: u64, min_lanes: u64, has_vision: bool, has_rope: bool) -> bool {
    ((((n) > (1_u64))) && (((((n) >= (min_lanes))) && (((has_vision) && (has_rope))))))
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
pub(crate) fn spec_request_runs_drafter(drafter_on: bool, spec_off: bool) -> bool {
    ((drafter_on) && ((!(spec_off))))
}

/// Whether a lane slot runs a speculative verify step, for a request that may have opted out of
/// speculation (`spec_off`): `ln_slot_uses_spec` with the drafter counted only when the request
/// runs it (`spec_request_runs_drafter`).
#[inline]
pub fn ln_slot_uses_spec_req(spec_off: bool, drafter_loaded: bool, host_picked: bool, spec_sampled_ok: bool, sampled: bool, want_logprobs: bool, spec_logprobs_ok: bool) -> bool {
    ln_slot_uses_spec(spec_request_runs_drafter(drafter_loaded, spec_off), host_picked, spec_sampled_ok, sampled, want_logprobs, spec_logprobs_ok)
}
