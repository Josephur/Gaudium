# Lanes: several requests served at once by one loaded engine (`--parallel N`).
# Formally specifies and proves:
#   - The lifecycle of one lane (free, prefill, decode, drain): a lane holds at most one request,
#     is freed only after its request ended, and only a decoding lane takes part in a step
#   - Where a request goes: the free lane that already holds the most of its prompt
#   - The device plan of N lanes beside the shared buffers, and its exact shortfall
#   - The slot table of a batched step: every slot's rows lie inside the chunks the step covers
#     and inside the slot's own lane
#
# Admission itself (how many lanes may be busy, an image request alone) is `lane_can_admit` in
# `lifecycle.bend`.

import Base
import nat_lemmas.bend as L
import tensor_bounds.bend as TB
import prefix_reuse.bend as PR
import lemmas.bend as G

# ============================================================================
# 1. Lane lifecycle
# ============================================================================

type LaneState is Data:
  LnFree{}
  LnPrefill{}
  LnDecode{}
  LnDrain{}

type LaneEvent is Data:
  EvLnAdmit{}
  EvLnPrefilled{}
  EvLnFinish{}
  EvLnFail{}
  EvLnRelease{}

# LnFree     no request (the lane may still hold the K/V rows and state of its last prompt)
# LnPrefill  its request's prompt is being prefilled
# LnDecode   its request decodes, one or more tokens per step
# LnDrain    its request ended (stop, length, cancel or an error); the report is not delivered yet
def ln_step(s: LaneState, ev: LaneEvent) -> LaneState:
  match s ev:
    case LnFree{} EvLnAdmit{}:
      LnPrefill{}
    case LnPrefill{} EvLnPrefilled{}:
      LnDecode{}
    case LnPrefill{} EvLnFinish{}:
      LnDrain{}
    case LnPrefill{} EvLnFail{}:
      LnDrain{}
    case LnDecode{} EvLnFinish{}:
      LnDrain{}
    case LnDecode{} EvLnFail{}:
      LnDrain{}
    case LnDrain{} EvLnRelease{}:
      LnFree{}
    case st _:
      st

def ln_is_free(s: LaneState) -> Bool:
  match s:
    case LnFree{}:
      True{}
    case _:
      False{}

def ln_is_drain(s: LaneState) -> Bool:
  match s:
    case LnDrain{}:
      True{}
    case _:
      False{}

# Lanes that run in a decode step.
def ln_in_batch(s: LaneState) -> Bool:
  match s:
    case LnDecode{}:
      True{}
    case _:
      False{}

# A free lane is where routing may send a new request.
def ln_route_eligible(s: LaneState) -> Bool:
  ln_is_free(s)

def ln_eq(a: LaneState, b: LaneState) -> Bool:
  match a b:
    case LnFree{} LnFree{}:
      True{}
    case LnPrefill{} LnPrefill{}:
      True{}
    case LnDecode{} LnDecode{}:
      True{}
    case LnDrain{} LnDrain{}:
      True{}
    case _ _:
      False{}

def ln_ev_is_admit(ev: LaneEvent) -> Bool:
  match ev:
    case EvLnAdmit{}:
      True{}
    case _:
      False{}

def ln_ev_is_release(ev: LaneEvent) -> Bool:
  match ev:
    case EvLnRelease{}:
      True{}
    case _:
      False{}

# Does the lifecycle allow `ev` in state `s`? Every allowed event moves the lane; one it does not
# allow leaves it where it was (the shell refuses it).
def ln_allows(s: LaneState, ev: LaneEvent) -> Bool:
  match s ev:
    case LnFree{} EvLnAdmit{}:
      True{}
    case LnPrefill{} EvLnPrefilled{}:
      True{}
    case LnPrefill{} EvLnFinish{}:
      True{}
    case LnPrefill{} EvLnFail{}:
      True{}
    case LnDecode{} EvLnFinish{}:
      True{}
    case LnDecode{} EvLnFail{}:
      True{}
    case LnDrain{} EvLnRelease{}:
      True{}
    case _ _:
      False{}

# Has a lane's request ended? It stopped at an end-of-sequence token, was cancelled, or has no
# token left in its budget.
def ln_run_done(eos: Bool, cancelled: Bool, +remaining: Nat) -> Bool:
  Bool.or(eos, Bool.or(cancelled, Nat.is_eq(remaining, 0n)))

# ============================================================================
# 1b. The lane session of a model (the server's queue)
# ============================================================================
#
# Requests for a model served with lanes wait in that model's queue; one session at a time hands
# them to the engine's lanes. Both decisions below are made under the queue's lock.

# A request arrives while a session is `active` or not: does it start one?
def ln_session_starts(active: Bool) -> Bool:
  Bool.not(active)

# Byte offset of slot `j`'s cursor in the host staging buffer of a step of `b` slots: the
# step's `b` token ids come first (4 bytes each), then one 64-byte block per slot.
def ln_stage_cursor(b: Nat, j: Nat) -> Nat:
  Nat.add(Nat.mul(b, 64n), Nat.mul(j, 64n))

# Does the session end, with no lane busy (`idle`) and a request waiting or not?
def ln_session_ends(idle: Bool, waiting: Bool) -> Bool:
  Bool.and(idle, Bool.not(waiting))

# Is a waiter for the card's turn due, so that no request may pass it over any more? It has waited
# `waited` (ms) against at most `max_wait`, and been passed over `skips` times against at most
# `max_skips`.
def turn_due(waited: Nat, max_wait: Nat, skips: Nat, max_skips: Nat) -> Bool:
  Bool.or(Nat.is_ge(waited, max_wait), Nat.is_ge(skips, max_skips))

# How a waiter for the card ranks when the card's next turn is given: a waiter whose turn is
# `due` first, then a waiter of the model `loaded` now (no reload), then the others. Between
# equal ranks the waiter that arrived first takes the turn (`turn_better` is strict).
def turn_rank(due: Bool, loaded: Bool) -> Nat:
  match due:
    case True{}:
      2n
    case False{}:
      match loaded:
        case True{}:
          1n
        case False{}:
          0n

# Does a waiter of rank `a`, later in arrival order, take the turn from the best so far (`b`)?
def turn_better(a: Nat, b: Nat) -> Bool:
  Nat.is_gt(a, b)

# A waiter's skip count after the card's turn went to a request that `passed` it over or not.
def ln_skips_after(skips: Nat, passed: Bool) -> Nat:
  match passed:
    case True{}:
      Nat.add(1n, skips)
    case False{}:
      skips

# The active requests a running lane session counts with `busy` lanes busy: at least one while it
# holds the card (so the card is not released under it).
def ln_session_active(busy: Nat) -> Nat:
  Nat.max(1n, busy)

# Does a request that arrived at `request` pass over a waiter for the card that arrived at
# `waiter` (both on one clock)? Only a waiter that arrived first is passed over.
def ln_passes_over(waiter: Nat, request: Nat) -> Bool:
  Nat.is_lt(waiter, request)

# Would admitting a session's next request (arrived at `request`) pass over the oldest waiter for
# the card (arrived at `waiter`), whose turn is `due`?
def ln_admission_blocked(due: Bool, waiter: Nat, request: Nat) -> Bool:
  Bool.and(due, ln_passes_over(waiter, request))

# Does a running session admit its next request, the admission being `blocked` or not?
def ln_session_admits(blocked: Bool) -> Bool:
  Bool.not(blocked)

# Does a session hand the card's turn back now, with no lane busy (`idle`), its next admission
# being `blocked`? It waits for its next turn then, keeping its requests queued.
def ln_session_yields(idle: Bool, blocked: Bool) -> Bool:
  Bool.and(idle, blocked)

# A lane's next row after a step that wrote `rows` rows at `cursor` and emitted `emitted`
# tokens: it moves past the rows the step accepted, never past the rows it wrote.
def ln_lane_cursor_next(cursor: Nat, emitted: Nat, rows: Nat) -> Nat:
  Nat.add(cursor, Nat.min(emitted, rows))

# The recurrent-state buffer (0 or 1) a lane's next step reads, after a step that read `p`: the
# one that step wrote.
def ln_lane_parity_next(p: Nat) -> Nat:
  Nat.sub(1n, p)

# What a lane session's driver does once the engine stopped serving: wait for the card's next
# turn (the session handed it back), fail the requests still queued (the engine stopped before its
# feed ended the session), or stop (the feed ended the session: nothing is queued).
type SessionAfter is Data:
  SaAgain{}
  SaFail{}
  SaDone{}

def ln_session_after_open(ok: Bool, yielded: Bool) -> SessionAfter:
  match ok:
    case True{}:
      match yielded:
        case True{}:
          SaAgain{}
        case False{}:
          SaFail{}
    case False{}:
      SaFail{}

# `ok`: the engine served without an error; `yielded`: the feed handed the card back; `ended`:
# the feed ended the session (it cleared the session's flag under the queue's lock, so a new
# arrival may already have started the next one: this driver only stops).
def ln_session_after(ok: Bool, yielded: Bool, ended: Bool) -> SessionAfter:
  match ended:
    case True{}:
      SaDone{}
    case False{}:
      ln_session_after_open(ok, yielded)

def ln_sa_done(a: SessionAfter) -> Bool:
  match a:
    case SaAgain{}: False{}
    case SaFail{}: False{}
    case SaDone{}: True{}

# What a running lane session does next.
type SessionMove is Data:
  SmEnd{}
  SmYield{}
  SmWait{}
  SmAdmit{}

def ln_session_move(ends: Bool, yields: Bool, admits: Bool, waiting: Bool) -> SessionMove:
  match ends:
    case True{}:
      SmEnd{}
    case False{}:
      match yields:
        case True{}:
          SmYield{}
        case False{}:
          match admits:
            case True{}:
              match waiting:
                case True{}:
                  SmAdmit{}
                case False{}:
                  SmWait{}
            case False{}:
              SmWait{}

# What a lane session does next, with no lane busy (`idle`) or not, a request `waiting` or not,
# and its next admission `blocked` (it would pass over a due waiter for the card) or not: end,
# hand the card's turn back, wait for its lanes, or admit the next request.
def ln_session_next(+idle: Bool, +waiting: Bool, +blocked: Bool) -> SessionMove:
  ln_session_move(
    ln_session_ends(idle, waiting),
    ln_session_yields(idle, blocked),
    ln_session_admits(blocked),
    waiting
  )

def ln_sm_ends(m: SessionMove) -> Bool:
  match m:
    case SmEnd{}: True{}
    case SmYield{}: False{}
    case SmWait{}: False{}
    case SmAdmit{}: False{}

def ln_sm_yields(m: SessionMove) -> Bool:
  match m:
    case SmEnd{}: False{}
    case SmYield{}: True{}
    case SmWait{}: False{}
    case SmAdmit{}: False{}

def ln_sm_waits(m: SessionMove) -> Bool:
  match m:
    case SmEnd{}: False{}
    case SmYield{}: False{}
    case SmWait{}: True{}
    case SmAdmit{}: False{}

def ln_sm_admits(m: SessionMove) -> Bool:
  match m:
    case SmEnd{}: False{}
    case SmYield{}: False{}
    case SmWait{}: False{}
    case SmAdmit{}: True{}

# ============================================================================
# 2. Routing a request to a lane
# ============================================================================

# Is free lane `a` a better place for a request than free lane `b`? `ra`: the prompt rows lane
# `a` would take over (resume); `la`: the rows of its held prompt the request would destroy
# (held but not shared: the conversation it holds loses them); `ca`: the rows its held prompt
# shares with the request; `sa`: when a request was last admitted to it. The larger net of rows taken over and
# rows kept wins (`ra + lb` against `rb + la`); between equals, more shared rows (a conversation
# stays in its lane); then the lane used longest ago.
def ln_route_better(+ra: Nat, +la: Nat, +ca: Nat, +sa: Nat, +rb: Nat, +lb: Nat, +cb: Nat, +sb: Nat) -> Bool:
  Bool.or(
    Nat.is_gt(Nat.add(lb, ra), Nat.add(la, rb)),
    Bool.and(
      Nat.is_eq(Nat.add(lb, ra), Nat.add(la, rb)),
      Bool.or(Nat.is_gt(ca, cb), Bool.and(Nat.is_eq(ca, cb), Nat.is_lt(sa, sb)))
    )
  )

# The routing clock after an admission at clock `c`: the admitted lane is stamped with it (when a
# request was last admitted to it, which routing reads: the lane used longest ago goes first).
def ln_admit_clock(c: Nat) -> Nat:
  Nat.add(1n, c)

# Rows of a lane's held prompt (`held`) that a request sharing `shared` of them destroys.
def ln_route_loss(held: Nat, shared: Nat) -> Nat:
  Nat.sub(held, shared)

# ============================================================================
# 3. The device plan of N lanes
# ============================================================================

# Bytes of `n` lanes of `lane_bytes` each beside `shared` bytes every lane uses.
def ln_plan_bytes(n: Nat, lane_bytes: Nat, shared: Nat) -> Nat:
  Nat.add(shared, Nat.mul(n, lane_bytes))

def ln_plan_fits(n: Nat, lane_bytes: Nat, shared: Nat, usable: Nat) -> Bool:
  Nat.is_le(ln_plan_bytes(n, lane_bytes, shared), usable)

# Bytes of the lanes' own caches in the device plan: `n` lanes of `kv` bytes (K/V caches and
# recurrent state), and `spec` bytes of speculative step buffers for every lane but the first
# (the first lane's are the speculative runtime's own, planned with it).
def ln_lane_arena_bytes(kv: Nat, spec: Nat, +n: Nat) -> Nat:
  Nat.add(Nat.mul(n, kv), Nat.mul(Nat.sub(n, 1n), spec))

# Bytes of the lanes' kept prefix positions: `n` lanes of `per_lane` positions of `slot` bytes.
def ln_lane_pfx_bytes(per_lane: Nat, slot: Nat, n: Nat) -> Nat:
  Nat.mul(n, Nat.mul(per_lane, slot))

# Kept prefix positions a load asks the plan for: `wanted` in each of `n` lanes.
def ln_lane_pfx_ask(wanted: Nat, n: Nat) -> Nat:
  Nat.mul(n, wanted)

# Allocation unit (bytes) of the activation arena (`engine/qwen3.rs::suballoc`).
def ln_arena_unit() -> Nat:
  256n

# Bytes the activation arena gives one buffer of the batched steps (`bytes`): at least one arena
# unit, rounded up to a multiple of it.
def ln_lane_buf_bytes(bytes: Nat) -> Nat:
  TB.align_up(Nat.max(bytes, ln_arena_unit()), ln_arena_unit())

# The total of the batched steps' buffers so far (`acc`), with one more buffer of `bytes`.
def ln_lane_bufs_add(acc: Nat, bytes: Nat) -> Nat:
  Nat.add(acc, ln_lane_buf_bytes(bytes))

# Bytes of the batched steps' io scalars: `count` buffers of `each` bytes, each as the arena
# allocates it.
def ln_lane_io_bytes(count: Nat, each: Nat) -> Nat:
  Nat.mul(count, ln_lane_buf_bytes(each))

# The device arena of the lanes' caches and state (`arena`) and their kept positions (`pfx`).
def ln_kv_arena_total(arena: Nat, pfx: Nat) -> Nat:
  Nat.add(arena, pfx)

# May an engine with `lanes` lanes have the host-RAM tier of prefix reuse? Only one lane, unless
# the tier keeps one prefix cache per lane (`per_lane`).
def ln_host_tier_ok(lanes: Nat, per_lane: Bool) -> Bool:
  Bool.or(Nat.is_le(lanes, 1n), per_lane)

# The shared part of a device plan of `total` bytes holding `n` lanes of `lane_bytes`: what the
# lane plan check is given beside the lanes.
def ln_plan_shared(total: Nat, +n: Nat, +lane_bytes: Nat) -> Nat:
  Nat.sub(total, Nat.mul(n, lane_bytes))

# Lanes of `lane_bytes` that fit beside `shared` bytes in `usable` bytes (the refusal says it).
def ln_lanes_fit(lane_bytes: Nat, shared: Nat, usable: Nat) -> Nat:
  Nat.div(Nat.sub(usable, shared), lane_bytes)

def ln_fit_extra_go(fits1: Bool, +step: Nat, +rem: Nat) -> Nat:
  match fits1:
    case False{}:
      0n
    case True{}:
      1n+Nat.div(rem, step)

def ln_fit_extra_core(+lane_bytes: Nat, +extra_per_lane: Nat, +shared: Nat, +usable: Nat) -> Nat:
  ln_fit_extra_go(
    Nat.is_le(Nat.add(shared, lane_bytes), usable),
    Nat.add(lane_bytes, extra_per_lane),
    Nat.sub(usable, Nat.add(shared, lane_bytes))
  )

# Maximum lanes of `lane_bytes` (plus `extra_per_lane` on each lane past lane 0 whenever
# `ln_use_per_lane_rope(n, min_lanes, has_vision, has_rope)` holds) that fit beside `shared`
# bytes (the n-lane shared part excluding per-lane extra bytes) in `usable` bytes.
def ln_lanes_fit_with_extra(
  +lane_bytes: Nat,
  +extra_per_lane: Nat,
  +shared: Nat,
  +usable: Nat,
  +min_lanes: Nat,
  has_vision: Bool,
  has_rope: Bool
) -> Nat:
  +plain = ln_lanes_fit(lane_bytes, shared, usable)
  +thresh = Nat.max(2n, min_lanes)
  +extra = ln_fit_extra_core(lane_bytes, extra_per_lane, shared, usable)
  +below = Nat.min(plain, Nat.sub(thresh, 1n))
  Bool.pick(Nat, Bool.and(has_vision, has_rope), Bool.pick(Nat, Nat.is_ge(extra, thresh), extra, below), plain)

# Kept prefix positions per lane when `granted` fit for all `n` lanes: the same count each.
def ln_prefix_per_lane(granted: Nat, n: Nat) -> Nat:
  Nat.div(granted, n)

# What a refused plan lacks (0 for a plan that fits).
def ln_plan_shortfall(n: Nat, lane_bytes: Nat, shared: Nat, usable: Nat) -> Nat:
  Nat.sub(ln_plan_bytes(n, lane_bytes, shared), usable)

# ============================================================================
# 4. The slot table of a batched step
# ============================================================================
#
# A step over `nch` chunks of `chunk` rows binds, for every slot, the first `nch` chunks of that
# slot's lane. A slot whose request writes rows up to `cursor + rows` (exclusive) needs them all
# inside those chunks, and the chunks inside its lane (`lane_chunks` chunks).

# Chunks that hold rows [0, cursor + rows): at least one.
def ln_slot_chunks(+cursor: Nat, +rows: Nat, +chunk: Nat) -> Nat:
  Nat.max(1n, Nat.div(Nat.add(Nat.add(cursor, rows), Nat.sub(chunk, 1n)), chunk))

# The chunks a step covers after one more slot is folded in (start from 0).
def ln_batch_chunks(+acc: Nat, +cursor: Nat, +rows: Nat, +chunk: Nat) -> Nat:
  Nat.max(acc, ln_slot_chunks(cursor, rows, chunk))

# The smallest power of two at least `n`, searched from `p` by doubling at most `fuel` times
# (`done`: `p` is already at least `n`).
def ln_pow2_up(fuel: Nat, done: Bool, +p: Nat, +n: Nat) -> Nat:
  match fuel:
    case 0n:
      p
    case 1n+f:
      match done:
        case True{}:
          p
        case False{}:
          ln_pow2_up(f, Nat.is_ge(Nat.add(p, p), n), Nat.add(p, p), n)

# The chunks a batched step covers when its slots need `need`: rounded up to a power of two, so
# one recipe serves every count up to it (a slot's chunks past its cursor are fully masked), and
# never past the lane's own `lane_chunks`.
def ln_step_chunks(+need: Nat, +lane_chunks: Nat) -> Nat:
  Nat.min(lane_chunks, Nat.max(need, ln_pow2_up(need, Nat.is_ge(1n, need), 1n, need)))

# May a slot run in a step over `nch` chunks? Its rows inside the chunks, the chunks inside its lane.
def ln_slot_fits(+cursor: Nat, +rows: Nat, +nch: Nat, +chunk: Nat, +lane_chunks: Nat) -> Bool:
  Bool.and(Nat.is_le(nch, lane_chunks), Nat.is_le(Nat.add(cursor, rows), Nat.mul(nch, chunk)))

# ============================================================================
# 4b. Which models are served with lanes
# ============================================================================

# How a model decodes: plainly, with a DSpine drafter, with another drafter that has batched
# speculative steps (DFlash2, an MTP chain), or with one that has none.
type LaneDrafter is Data:
  LdNone{}
  LdDSpine{}
  LdBatched{}
  LdOther{}

# Which kinds of decode have batched steps for several lanes: plain decode, DSpine, and the other
# drafters with batched steps.
def ln_drafter_ok(d: LaneDrafter) -> Bool:
  match d:
    case LdNone{}:
      True{}
    case LdDSpine{}:
      True{}
    case LdBatched{}:
      True{}
    case LdOther{}:
      False{}

# Does a speculative lane whose next row is `cursor` take the batched step of `rows` rows, in a
# context of `max_ctx` rows? Otherwise it takes single-row steps, which draft nothing, to the
# end of its request (as a single stream does near the end of its context).
def ln_spec_batched(cursor: Nat, rows: Nat, max_ctx: Nat) -> Bool:
  Nat.is_le(Nat.add(cursor, rows), max_ctx)

# Of two draft widths asked for, the one lanes step at (every lane verifies the same rows in a
# launch, and the state rings are sized for it); folded over every width asked for.
def ln_lane_width_pick(+a: Nat, +b: Nat) -> Nat:
  Nat.min(a, b)

# The kind of drafter the lane rule judges, for a load with a drafter (`has`) or not, a DSpine
# drafter (`dspine`) or another, whose verify rows are in a form the batched speculative steps are
# built for (`batched_form`: today the checkpointed and the replayed DeltaNet verify rows) or not.
def ln_lane_drafter_of(has: Bool, dspine: Bool, batched_form: Bool) -> LaneDrafter:
  match has:
    case False{}:
      LdNone{}
    case True{}:
      match dspine:
        case True{}:
          match batched_form:
            case True{}:
              LdDSpine{}
            case False{}:
              LdOther{}
        case False{}:
          LdOther{}

# The drafter of a load.
type DraftKind is Data:
  DkDSpine{}
  DkDFlash2{}
  DkMtp{}
  DkOther{}

# A drafter with batched steps, by whether its verify rows are in a form those are built for.
def ln_lane_batched(batched_form: Bool) -> LaneDrafter:
  match batched_form:
    case True{}:
      LdBatched{}
    case False{}:
      ln_lane_drafter_of(True{}, False{}, False{})

# The kind of drafter the lane rule judges, by the load's drafter: DFlash2 or an MTP chain
# with verify rows in a form the batched steps are built for, else as `ln_lane_drafter_of` judges it.
def ln_lane_kind(has: Bool, k: DraftKind, batched_form: Bool) -> LaneDrafter:
  match has:
    case False{}:
      LdNone{}
    case True{}:
      match k:
        case DkDSpine{}:
          ln_lane_drafter_of(True{}, True{}, batched_form)
        case DkDFlash2{}:
          ln_lane_batched(batched_form)
        case DkMtp{}:
          ln_lane_batched(batched_form)
        case DkOther{}:
          ln_lane_drafter_of(True{}, False{}, batched_form)

def ln_ld_is_none(d: LaneDrafter) -> Bool:
  match d:
    case LdNone{}: True{}
    case LdDSpine{}: False{}
    case LdBatched{}: False{}
    case LdOther{}: False{}

def ln_ld_is_dspine(d: LaneDrafter) -> Bool:
  match d:
    case LdNone{}: False{}
    case LdDSpine{}: True{}
    case LdBatched{}: False{}
    case LdOther{}: False{}

def ln_dk_is_dspine(k: DraftKind) -> Bool:
  match k:
    case DkDSpine{}: True{}
    case DkDFlash2{}: False{}
    case DkMtp{}: False{}
    case DkOther{}: False{}

# The drafters whose batched speculative steps the engine builds.
def ln_dk_has_batched(k: DraftKind) -> Bool:
  match k:
    case DkDSpine{}: True{}
    case DkDFlash2{}: True{}
    case DkMtp{}: True{}
    case DkOther{}: False{}

# The drafters whose batched steps a mixture-of-experts load runs (none, an MTP chain, or DFlash2).
def ln_moe_drafter_ok(d: LaneDrafter) -> Bool:
  match d:
    case LdNone{}: True{}
    case LdDSpine{}: False{}
    case LdBatched{}: True{}
    case LdOther{}: False{}

# May the experts of a load be read by a batched step? Not when they are kept behind an expert
# cache (`cached`), unless that cache serves batched steps (`cache_batches`).
def ln_experts_batch(cached: Bool, cache_batches: Bool) -> Bool:
  Bool.or(Bool.not(cached), cache_batches)

# Are the batched steps of this load's engine ones it may run? A dense model's always; a
# mixture-of-experts model's when they were asked for, its experts may be read by a batched step
# (uncached or held on-card without host slots), and its drafter is one they run with (regardless of
# whether the experts run routed or dense-masked).
def ln_moe_lanes_ok(is_moe: Bool, asked: Bool, routed: Bool, cached: Bool, cache_batches: Bool, d: LaneDrafter) -> Bool:
  match is_moe:
    case False{}:
      True{}
    case True{}:
      Bool.and(ln_experts_batch(cached, cache_batches), Bool.and(asked, ln_moe_drafter_ok(d)))

# Does a load get lanes? Its engine has batched steps (`engine_ok`), its drafter has, and it is
# not a calibration load (which runs one request at a time).
def ln_lanes_ok(engine_ok: Bool, d: LaneDrafter, calibrating: Bool) -> Bool:
  Bool.and(engine_ok, Bool.and(ln_drafter_ok(d), Bool.not(calibrating)))

# Lanes a model is served with: the lanes asked for (at least one, at most `max`, the most the
# batched step graphs are built for) when its engine and its drafter have batched steps,
# otherwise one.
def ln_served_lanes(+requested: Nat, +max: Nat, ok: Bool) -> Nat:
  match ok:
    case True{}:
      Nat.min(Nat.max(1n, max), Nat.max(1n, requested))
    case False{}:
      1n

# ============================================================================
# 5. Helper lemmas (erased before Rust codegen)
# ============================================================================

def ln_gt_succ_add(+b: Nat, +e: Nat) -> {True{} == Nat.is_gt(1n+Nat.add(b, e), b) : Bool}:
  match b:
    case 0n:
      {==}
    case 1n+bp:
      ln_gt_succ_add(bp, e)

def ln_gt_refl_false(+n: Nat) -> {False{} == Nat.is_gt(n, n) : Bool}:
  match n:
    case 0n:
      {==}
    case 1n+p:
      ln_gt_refl_false(p)

def ln_lt_refl_false(+n: Nat) -> {False{} == Nat.is_lt(n, n) : Bool}:
  match n:
    case 0n:
      {==}
    case 1n+p:
      ln_lt_refl_false(p)

def ln_eq_refl_true(+n: Nat) -> {True{} == Nat.is_eq(n, n) : Bool}:
  match n:
    case 0n:
      {==}
    case 1n+p:
      ln_eq_refl_true(p)

def ln_le_iff_sub_zero(+a: Nat, +b: Nat) -> {Nat.is_le(a, b) == Nat.is_eq(Nat.sub(a, b), 0n) : Bool}:
  match a b:
    case 0n 0n:
      {==}
    case 0n 1n+bp:
      {==}
    case 1n+ap 0n:
      {==}
    case 1n+ap 1n+bp:
      ln_le_iff_sub_zero(ap, bp)

def ln_min_ge(+a: Nat, +b: Nat, +c: Nat, ha: {Nat.is_le(c, a) == True{} : Bool}, hb: {Nat.is_le(c, b) == True{} : Bool}) -> {Nat.is_le(c, Nat.min(a, b)) == True{} : Bool}:
  match a b:
    case 0n _:
      ha
    case 1n+ap 0n:
      hb
    case 1n+ap 1n+bp:
      match c:
        case 0n:
          {==}
        case 1n+cp:
          ln_min_ge(ap, bp, cp, ha, hb)

def ln_cover_aux(+need: Nat, +lc: Nat, b: Bool, e: {Nat.is_lt(lc, need) == b : Bool}) -> {Bool.or(b, Nat.is_le(need, ln_step_chunks(need, lc))) == True{} : Bool}:
  match b:
    case True{}:
      {==}
    case False{}:
      ln_min_ge(lc, Nat.max(need, ln_pow2_up(need, Nat.is_ge(1n, need), 1n, need)), need, L.nat_not_lt_imp_le(lc, need, e), L.nat_max_ge_l(need, ln_pow2_up(need, Nat.is_ge(1n, need), 1n, need)))

def ln_div_mul_le(+a: Nat, +bp: Nat) -> {Nat.is_le(Nat.mul(Nat.div(a, 1n+bp), 1n+bp), a) == True{} : Bool}:
  L.nat_le_subst_r(Nat.mul(Nat.div(a, 1n+bp), 1n+bp), Nat.add(Nat.mul(Nat.div(a, 1n+bp), 1n+bp), Nat.mod(a, 1n+bp)), a, L.nat_div_mod_r(a, bp), L.nat_add_le_r(Nat.mul(Nat.div(a, 1n+bp), 1n+bp), Nat.mod(a, 1n+bp)))

def ln_fit_count_aux(+bp: Nat, +sh: Nat, +u: Nat, b: Bool, e: {Nat.is_lt(u, sh) == b : Bool}) -> {Bool.or(b, ln_plan_fits(ln_lanes_fit(1n+bp, sh, u), 1n+bp, sh, u)) == True{} : Bool}:
  match b:
    case True{}:
      {==}
    case False{}:
      L.nat_le_subst_r(Nat.add(sh, Nat.mul(Nat.div(Nat.sub(u, sh), 1n+bp), 1n+bp)), Nat.add(Nat.sub(u, sh), sh), u, L.nat_sub_add_cancel(u, sh, L.nat_not_lt_imp_le(u, sh, e)), L.nat_le_subst_r(Nat.add(sh, Nat.mul(Nat.div(Nat.sub(u, sh), 1n+bp), 1n+bp)), Nat.add(sh, Nat.sub(u, sh)), Nat.add(Nat.sub(u, sh), sh), L.nat_add_comm(sh, Nat.sub(u, sh)), L.nat_add_le_mono(sh, sh, Nat.mul(Nat.div(Nat.sub(u, sh), 1n+bp), 1n+bp), Nat.sub(u, sh), L.nat_le_refl(sh), ln_div_mul_le(Nat.sub(u, sh), bp))))

def ln_min_ge1(+a: Nat, +b: Nat) -> {Nat.is_le(1n, Nat.min(Nat.max(1n, a), Nat.max(1n, b))) == True{} : Bool}:
  ln_min_ge(Nat.max(1n, a), Nat.max(1n, b), 1n, L.nat_max_ge_l(1n, a), L.nat_max_ge_l(1n, b))

def ln_fit_within(
  +c: Nat,
  +r: Nat,
  +n: Nat,
  +ch: Nat,
  +lc: Nat,
  b1: Bool,
  e1: {Nat.is_le(n, lc) == b1 : Bool},
  b2: Bool,
  e2: {Nat.is_le(Nat.add(c, r), Nat.mul(n, ch)) == b2 : Bool}
) -> {Bool.and(Bool.and(b1, b2), Nat.is_lt(Nat.mul(lc, ch), Nat.add(c, r))) == False{} : Bool}:
  match b1:
    case False{}:
      {==}
    case True{}:
      match b2:
        case False{}:
          {==}
        case True{}:
          L.nat_le_lt_false(Nat.mul(lc, ch), Nat.add(c, r), L.nat_le_trans(Nat.add(c, r), Nat.mul(n, ch), Nat.mul(lc, ch), e2, L.nat_mul_le_mono_r(n, lc, ch, e1)))

def ln_fit_covered(
  +c: Nat,
  +r: Nat,
  +n: Nat,
  +ch: Nat,
  b1: Bool,
  b2: Bool,
  e2: {Nat.is_le(Nat.add(c, r), Nat.mul(n, ch)) == b2 : Bool}
) -> {Bool.and(Bool.and(b1, b2), Nat.is_lt(Nat.mul(n, ch), Nat.add(c, r))) == False{} : Bool}:
  match b1:
    case False{}:
      {==}
    case True{}:
      match b2:
        case False{}:
          {==}
        case True{}:
          L.nat_le_lt_false(Nat.mul(n, ch), Nat.add(c, r), e2)

# ============================================================================
# 6. Laws
# ============================================================================

# promise: a lane that holds a request is never given a second one: admission changes only a free lane.
law ln_busy_ignores_admit:
  for +s: LaneState
  {Bool.or(ln_is_free(s), ln_eq(ln_step(s, EvLnAdmit{}), s)) == True{} : Bool}

def ln_busy_ignores_admit(s):
  match s:
    case LnFree{}: {==}
    case LnPrefill{}: {==}
    case LnDecode{}: {==}
    case LnDrain{}: {==}

# promise: admitting a request to a free lane makes the lane busy.
law ln_admit_takes_lane:
  {ln_is_free(ln_step(LnFree{}, EvLnAdmit{})) == False{} : Bool}

def ln_admit_takes_lane():
  {==}

# promise: a free lane leaves the free state only when a request is admitted to it.
law ln_free_left_only_by_admit:
  for +ev: LaneEvent
  {Bool.or(ln_ev_is_admit(ev), ln_is_free(ln_step(LnFree{}, ev))) == True{} : Bool}

def ln_free_left_only_by_admit(ev):
  match ev:
    case EvLnAdmit{}: {==}
    case EvLnPrefilled{}: {==}
    case EvLnFinish{}: {==}
    case EvLnFail{}: {==}
    case EvLnRelease{}: {==}

# promise: a lane is freed only after its request ended, never while it prefills or decodes.
law ln_release_only_drained:
  for +s: LaneState
  {Bool.or(ln_is_drain(s), ln_eq(ln_step(s, EvLnRelease{}), s)) == True{} : Bool}

def ln_release_only_drained(s):
  match s:
    case LnFree{}: {==}
    case LnPrefill{}: {==}
    case LnDecode{}: {==}
    case LnDrain{}: {==}

# promise: a lane whose request finished takes part in no further step.
law ln_finish_leaves_batch:
  for s: LaneState
  {ln_in_batch(ln_step(s, EvLnFinish{})) == False{} : Bool}

def ln_finish_leaves_batch(s):
  match s:
    case LnFree{}: {==}
    case LnPrefill{}: {==}
    case LnDecode{}: {==}
    case LnDrain{}: {==}

# promise: a lane whose request failed takes part in no further step.
law ln_fail_leaves_batch:
  for s: LaneState
  {ln_in_batch(ln_step(s, EvLnFail{})) == False{} : Bool}

def ln_fail_leaves_batch(s):
  match s:
    case LnFree{}: {==}
    case LnPrefill{}: {==}
    case LnDecode{}: {==}
    case LnDrain{}: {==}

# promise: a free lane never takes part in a step.
law ln_batch_lane_busy:
  for +s: LaneState
  {Bool.and(ln_in_batch(s), ln_is_free(s)) == False{} : Bool}

def ln_batch_lane_busy(s):
  match s:
    case LnFree{}: {==}
    case LnPrefill{}: {==}
    case LnDecode{}: {==}
    case LnDrain{}: {==}

# promise: a request is routed only to a free lane, never to a lane that holds a request.
law ln_route_only_free:
  for +s: LaneState
  {Bool.and(ln_route_eligible(s), Bool.not(ln_is_free(s))) == False{} : Bool}

def ln_route_only_free(s):
  match s:
    case LnFree{}: {==}
    case LnPrefill{}: {==}
    case LnDecode{}: {==}
    case LnDrain{}: {==}

# promise: no lane is a better place than itself: the routing order is strict.
law ln_route_irreflexive:
  for +r: Nat
  for +l: Nat
  for +c: Nat
  for +s: Nat
  {ln_route_better(r, l, c, s, r, l, c, s) == False{} : Bool}

def ln_route_irreflexive(r, l, c, s):
  %ln_gt_refl_false(Nat.add(l, r)) : {Bool.or(_, Bool.and(Nat.is_eq(Nat.add(l, r), Nat.add(l, r)), Bool.or(Nat.is_gt(c, c), Bool.and(Nat.is_eq(c, c), Nat.is_lt(s, s))))) == False{} : Bool}
  %ln_eq_refl_true(Nat.add(l, r)) : {Bool.or(False{}, Bool.and(_, Bool.or(Nat.is_gt(c, c), Bool.and(Nat.is_eq(c, c), Nat.is_lt(s, s))))) == False{} : Bool}
  %ln_gt_refl_false(c) : {Bool.or(False{}, Bool.and(True{}, Bool.or(_, Bool.and(Nat.is_eq(c, c), Nat.is_lt(s, s))))) == False{} : Bool}
  %ln_eq_refl_true(c) : {Bool.or(False{}, Bool.and(True{}, Bool.or(False{}, Bool.and(_, Nat.is_lt(s, s))))) == False{} : Bool}
  %ln_lt_refl_false(s) : {Bool.or(False{}, Bool.and(True{}, Bool.or(False{}, Bool.and(True{}, _)))) == False{} : Bool}
  {==}

# promise: a lane plan is refused exactly when it lacks device memory, and then it reports a positive shortfall.
law ln_plan_fits_iff_no_shortfall:
  for +n: Nat
  for +lb: Nat
  for +sh: Nat
  for +u: Nat
  {ln_plan_fits(n, lb, sh, u) == Nat.is_eq(ln_plan_shortfall(n, lb, sh, u), 0n) : Bool}

def ln_plan_fits_iff_no_shortfall(n, lb, sh, u):
  ln_le_iff_sub_zero(Nat.add(sh, Nat.mul(n, lb)), u)

# promise: folding one more slot into a batched step never shrinks the chunks it covers.
law ln_batch_chunks_keeps_acc:
  for +acc: Nat
  for +c: Nat
  for +r: Nat
  for +ch: Nat
  {Nat.is_le(acc, ln_batch_chunks(acc, c, r, ch)) == True{} : Bool}

def ln_batch_chunks_keeps_acc(acc, c, r, ch):
  L.nat_max_ge_l(acc, ln_slot_chunks(c, r, ch))

# promise: a batched step covers at least the chunks of every slot folded into it.
law ln_batch_chunks_covers_slot:
  for +acc: Nat
  for +c: Nat
  for +r: Nat
  for +ch: Nat
  {Nat.is_le(ln_slot_chunks(c, r, ch), ln_batch_chunks(acc, c, r, ch)) == True{} : Bool}

def ln_batch_chunks_covers_slot(acc, c, r, ch):
  L.nat_max_ge_r(acc, ln_slot_chunks(c, r, ch))

# promise: a slot the batch check accepts never writes a row past the chunks its lane owns.
law ln_slot_fits_within_lane:
  for +c: Nat
  for +r: Nat
  for +n: Nat
  for +ch: Nat
  for +lc: Nat
  {Bool.and(ln_slot_fits(c, r, n, ch, lc), Nat.is_lt(Nat.mul(lc, ch), Nat.add(c, r))) == False{} : Bool}

def ln_slot_fits_within_lane(c, r, n, ch, lc):
  ln_fit_within(c, r, n, ch, lc, Nat.is_le(n, lc), {==}, Nat.is_le(Nat.add(c, r), Nat.mul(n, ch)), {==})

# promise: a slot the batch check accepts never writes a row past the chunks the step covers.
law ln_slot_fits_covered:
  for +c: Nat
  for +r: Nat
  for +n: Nat
  for +ch: Nat
  for +lc: Nat
  {Bool.and(ln_slot_fits(c, r, n, ch, lc), Nat.is_lt(Nat.mul(n, ch), Nat.add(c, r))) == False{} : Bool}

def ln_slot_fits_covered(c, r, n, ch, lc):
  ln_fit_covered(c, r, n, ch, Nat.is_le(n, lc), Nat.is_le(Nat.add(c, r), Nat.mul(n, ch)), {==})

# promise: a model whose engine or drafter has no batched steps is served with one lane.
law ln_served_lanes_one_without_batching:
  for +r: Nat
  for +m: Nat
  {Nat.is_le(ln_served_lanes(r, m, False{}), 1n) == True{} : Bool}

def ln_served_lanes_one_without_batching(r, m):
  {==}

# promise: a model is always served with at least one lane.
law ln_served_lanes_at_least_one:
  for +r: Nat
  for +m: Nat
  for +ok: Bool
  {Nat.is_le(1n, ln_served_lanes(r, m, ok)) == True{} : Bool}

def ln_served_lanes_at_least_one(r, m, ok):
  match ok:
    case True{}:
      ln_min_ge1(m, r)
    case False{}:
      {==}

# promise: a model is never served with more lanes than were asked for.
law ln_served_lanes_within_request:
  for +r: Nat
  for +m: Nat
  for +ok: Bool
  {Nat.is_le(ln_served_lanes(1n+r, m, ok), 1n+r) == True{} : Bool}

def ln_served_lanes_within_request(r, m, ok):
  match r:
    case 0n:
      match ok:
        case True{}:
          L.nat_min_le_r(Nat.max(1n, m), Nat.max(1n, 1n))
        case False{}: {==}
    case 1n+rp:
      match ok:
        case True{}:
          L.nat_min_le_r(Nat.max(1n, m), Nat.max(1n, 1n+1n+rp))
        case False{}: {==}

# promise: a model is never served with more lanes than the batched step graphs are built for.
law ln_served_lanes_within_max:
  for +r: Nat
  for +m: Nat
  for +ok: Bool
  {Nat.is_le(ln_served_lanes(r, 1n+m, ok), 1n+m) == True{} : Bool}

def ln_served_lanes_within_max(r, m, ok):
  match m:
    case 0n:
      match ok:
        case True{}:
          L.nat_min_le_l(Nat.max(1n, 1n), Nat.max(1n, r))
        case False{}: {==}
    case 1n+mp:
      match ok:
        case True{}:
          L.nat_min_le_l(Nat.max(1n, 1n+1n+mp), Nat.max(1n, r))
        case False{}: {==}

# promise: a batched step never covers more chunks than a lane owns.
law ln_step_chunks_within_lane:
  for +need: Nat
  for +lc: Nat
  {Nat.is_le(ln_step_chunks(need, lc), lc) == True{} : Bool}

def ln_step_chunks_within_lane(need, lc):
  L.nat_min_le_l(lc, Nat.max(need, ln_pow2_up(need, Nat.is_ge(1n, need), 1n, need)))

# promise: a batched step covers every chunk its slots need whenever a lane can hold them.
law ln_step_chunks_cover_need:
  for +need: Nat
  for +lc: Nat
  {Bool.or(Nat.is_lt(lc, need), Nat.is_le(need, ln_step_chunks(need, lc))) == True{} : Bool}

def ln_step_chunks_cover_need(need, lc):
  ln_cover_aux(need, lc, Nat.is_lt(lc, need), {==})

# promise: a lane whose request ended leaves that state only when its report is delivered and it is released.
law ln_drain_left_only_by_release:
  for +ev: LaneEvent
  {Bool.or(ln_ev_is_release(ev), ln_is_drain(ln_step(LnDrain{}, ev))) == True{} : Bool}

def ln_drain_left_only_by_release(ev):
  match ev:
    case EvLnAdmit{}: {==}
    case EvLnPrefilled{}: {==}
    case EvLnFinish{}: {==}
    case EvLnFail{}: {==}
    case EvLnRelease{}: {==}

# promise: an event the lane lifecycle allows always moves the lane to another state, and one it refuses leaves the lane as it was.
law ln_allowed_moves:
  for +s: LaneState
  for +ev: LaneEvent
  {ln_allows(s, ev) == Bool.not(ln_eq(ln_step(s, ev), s)) : Bool}

def ln_allowed_moves(s, ev):
  match s ev:
    case LnFree{} EvLnAdmit{}: {==}
    case LnFree{} EvLnPrefilled{}: {==}
    case LnFree{} EvLnFinish{}: {==}
    case LnFree{} EvLnFail{}: {==}
    case LnFree{} EvLnRelease{}: {==}
    case LnPrefill{} EvLnAdmit{}: {==}
    case LnPrefill{} EvLnPrefilled{}: {==}
    case LnPrefill{} EvLnFinish{}: {==}
    case LnPrefill{} EvLnFail{}: {==}
    case LnPrefill{} EvLnRelease{}: {==}
    case LnDecode{} EvLnAdmit{}: {==}
    case LnDecode{} EvLnPrefilled{}: {==}
    case LnDecode{} EvLnFinish{}: {==}
    case LnDecode{} EvLnFail{}: {==}
    case LnDecode{} EvLnRelease{}: {==}
    case LnDrain{} EvLnAdmit{}: {==}
    case LnDrain{} EvLnPrefilled{}: {==}
    case LnDrain{} EvLnFinish{}: {==}
    case LnDrain{} EvLnFail{}: {==}
    case LnDrain{} EvLnRelease{}: {==}

# promise: a request with no token left in its budget has ended.
law ln_run_done_at_budget_end:
  for +e: Bool
  for +c: Bool
  {ln_run_done(e, c, 0n) == True{} : Bool}

def ln_run_done_at_budget_end(e, c):
  match e c:
    case True{} _: {==}
    case False{} True{}: {==}
    case False{} False{}: {==}

# promise: a request that arrives while no session runs for its model starts one, so it is never left without one.
law ln_session_never_neither:
  for +a: Bool
  {Bool.or(a, ln_session_starts(a)) == True{} : Bool}

def ln_session_never_neither(a):
  match a:
    case True{}: {==}
    case False{}: {==}

# promise: a lane session never ends while a request waits.
law ln_session_waits_for_queue:
  for +i: Bool
  {ln_session_ends(i, True{}) == False{} : Bool}

def ln_session_waits_for_queue(i):
  match i:
    case True{}: {==}
    case False{}: {==}

# promise: a lane session never ends while a lane is busy.
law ln_session_waits_for_lanes:
  for +w: Bool
  {ln_session_ends(False{}, w) == False{} : Bool}

def ln_session_waits_for_lanes(w):
  {==}

# promise: the lanes of a plan are always counted in full in its bytes.
law ln_plan_counts_every_lane:
  for +n: Nat
  for +lb: Nat
  for +sh: Nat
  {Nat.is_le(Nat.mul(n, lb), ln_plan_bytes(n, lb, sh)) == True{} : Bool}

def ln_plan_counts_every_lane(n, lb, sh):
  L.nat_add_le_l(sh, Nat.mul(n, lb))

# promise: the shared part of a plan is always counted in full in its bytes.
law ln_plan_counts_shared:
  for +n: Nat
  for +lb: Nat
  for +sh: Nat
  {Nat.is_le(sh, ln_plan_bytes(n, lb, sh)) == True{} : Bool}

def ln_plan_counts_shared(n, lb, sh):
  L.nat_add_le_r(sh, Nat.mul(n, lb))

# promise: the lane count a refused plan reports as fitting does fit, whenever the shared part does.
law ln_lanes_fit_fits:
  for +bp: Nat
  for +sh: Nat
  for +u: Nat
  {Bool.or(Nat.is_lt(u, sh), ln_plan_fits(ln_lanes_fit(1n+bp, sh, u), 1n+bp, sh, u)) == True{} : Bool}

def ln_lanes_fit_fits(bp, sh, u):
  ln_fit_count_aux(bp, sh, u, Nat.is_lt(u, sh), {==})

# promise: the lanes together never get more kept prefix positions than were granted for them.
law ln_prefix_per_lane_within_grant:
  for +g: Nat
  for +np: Nat
  {Nat.is_le(Nat.mul(ln_prefix_per_lane(g, 1n+np), 1n+np), g) == True{} : Bool}

def ln_prefix_per_lane_within_grant(g, np):
  ln_div_mul_le(g, np)

# promise: a cancelled request has ended.
law ln_run_done_when_cancelled:
  for +e: Bool
  for +r: Nat
  {ln_run_done(e, True{}, r) == True{} : Bool}

def ln_run_done_when_cancelled(e, r):
  match e:
    case True{}: {==}
    case False{}: {==}

# promise: a request that produced an end-of-sequence token has ended.
law ln_run_done_at_eos:
  for +c: Bool
  for +r: Nat
  {ln_run_done(True{}, c, r) == True{} : Bool}

def ln_run_done_at_eos(c, r):
  {==}

# promise: a plan's bytes hold its shared part and all its lanes together.
law ln_plan_counts_all:
  for +n: Nat
  for +lb: Nat
  for +sh: Nat
  {Nat.is_le(Nat.add(sh, Nat.mul(n, lb)), ln_plan_bytes(n, lb, sh)) == True{} : Bool}

def ln_plan_counts_all(n, lb, sh):
  L.nat_le_refl(Nat.add(sh, Nat.mul(n, lb)))

# promise: every free lane is one routing may send a request to.
law ln_free_lane_routable:
  for +s: LaneState
  {Bool.or(Bool.not(ln_is_free(s)), ln_route_eligible(s)) == True{} : Bool}

def ln_free_lane_routable(s):
  match s:
    case LnFree{}: {==}
    case LnPrefill{}: {==}
    case LnDecode{}: {==}
    case LnDrain{}: {==}

# promise: a request that arrives while its model's session runs never starts a second one.
law ln_session_once:
  {ln_session_starts(True{}) == False{} : Bool}

def ln_session_once():
  {==}

# promise: a calibration load is never given lanes.
law ln_lanes_never_calibrating:
  for +e: Bool
  for +d: LaneDrafter
  {ln_lanes_ok(e, d, True{}) == False{} : Bool}

def ln_lanes_never_calibrating(e, d):
  match e d:
    case True{} LdNone{}: {==}
    case True{} LdDSpine{}: {==}
    case True{} LdBatched{}: {==}
    case True{} LdOther{}: {==}
    case False{} _: {==}

# promise: a mixture-of-experts load whose experts are kept behind a cache that serves one step at a time is never given lanes.
# catches: the cache ignored (ln_experts_batch always true)
law ln_moe_cached_no_lanes:
  for +a: Bool
  for +r: Bool
  for +d: LaneDrafter
  {ln_moe_lanes_ok(True{}, a, r, True{}, False{}, d) == False{} : Bool}

def ln_moe_cached_no_lanes(a, r, d):
  {==}

# promise: the rule for mixture-of-experts models never takes a dense model's lanes away.
# catches: the request flag asked of a dense model as well
law ln_dense_keeps_lanes:
  for +a: Bool
  for +r: Bool
  for +c: Bool
  for +b: Bool
  for +d: LaneDrafter
  {ln_moe_lanes_ok(False{}, a, r, c, b, d) == True{} : Bool}

def ln_dense_keeps_lanes(a, r, c, b, d):
  {==}

# promise: an engine without batched steps is never given lanes, whatever its drafter.
law ln_lanes_need_engine:
  for +d: LaneDrafter
  for +c: Bool
  {ln_lanes_ok(False{}, d, c) == False{} : Bool}

def ln_lanes_need_engine(d, c):
  {==}

# promise: a load whose drafter has no batched steps is never given lanes.
law ln_lanes_need_drafter:
  for +e: Bool
  for +d: LaneDrafter
  for +c: Bool
  {Bool.and(ln_lanes_ok(e, d, c), Bool.not(ln_drafter_ok(d))) == False{} : Bool}

def ln_lanes_need_drafter(e, d, c):
  match e d c:
    case True{} LdNone{} True{}: {==}
    case True{} LdNone{} False{}: {==}
    case True{} LdDSpine{} True{}: {==}
    case True{} LdDSpine{} False{}: {==}
    case True{} LdBatched{} True{}: {==}
    case True{} LdBatched{} False{}: {==}
    case True{} LdOther{} True{}: {==}
    case True{} LdOther{} False{}: {==}
    case False{} LdNone{} _: {==}
    case False{} LdDSpine{} _: {==}
    case False{} LdBatched{} _: {==}
    case False{} LdOther{} _: {==}

# promise: a slot's cursor in the host staging buffer never lies inside the step's token ids.
law ln_stage_cursor_after_ids:
  for +b: Nat
  for +j: Nat
  {Nat.is_le(Nat.mul(b, 4n), ln_stage_cursor(b, j)) == True{} : Bool}

def ln_stage_cursor_after_ids(b, j):
  L.nat_le_trans(Nat.mul(b, 4n), Nat.mul(b, 64n), Nat.add(Nat.mul(b, 64n), Nat.mul(j, 64n)), L.nat_mul_le_mono_l(b, 4n, 64n, {==}), L.nat_add_le_r(Nat.mul(b, 64n), Nat.mul(j, 64n)))

# promise: two slots' cursors in the host staging buffer never overlap.
law ln_stage_cursors_apart:
  for +b: Nat
  for +j: Nat
  {Nat.is_le(Nat.add(ln_stage_cursor(b, j), 4n), ln_stage_cursor(b, 1n+j)) == True{} : Bool}

def ln_stage_cursors_apart(b, j):
  L.nat_le_trans(
    Nat.add(Nat.add(Nat.mul(b, 64n), Nat.mul(j, 64n)), 4n),
    Nat.add(Nat.mul(b, 64n), Nat.add(Nat.mul(j, 64n), 4n)),
    Nat.add(Nat.mul(b, 64n), Nat.add(64n, Nat.mul(j, 64n))),
    L.nat_le_subst_r(Nat.add(Nat.add(Nat.mul(b, 64n), Nat.mul(j, 64n)), 4n), Nat.add(Nat.add(Nat.mul(b, 64n), Nat.mul(j, 64n)), 4n), Nat.add(Nat.mul(b, 64n), Nat.add(Nat.mul(j, 64n), 4n)), L.nat_add_assoc(Nat.mul(b, 64n), Nat.mul(j, 64n), 4n), L.nat_le_refl(Nat.add(Nat.add(Nat.mul(b, 64n), Nat.mul(j, 64n)), 4n))),
    L.nat_add_le_mono(Nat.mul(b, 64n), Nat.mul(b, 64n), Nat.add(Nat.mul(j, 64n), 4n), Nat.add(64n, Nat.mul(j, 64n)), L.nat_le_refl(Nat.mul(b, 64n)), L.nat_le_trans(Nat.add(Nat.mul(j, 64n), 4n), Nat.add(4n, Nat.mul(j, 64n)), Nat.add(64n, Nat.mul(j, 64n)), L.nat_le_subst_r(Nat.add(Nat.mul(j, 64n), 4n), Nat.add(Nat.mul(j, 64n), 4n), Nat.add(4n, Nat.mul(j, 64n)), L.nat_add_comm(Nat.mul(j, 64n), 4n), L.nat_le_refl(Nat.add(Nat.mul(j, 64n), 4n))), L.nat_add_le_mono(4n, 64n, Nat.mul(j, 64n), Nat.mul(j, 64n), {==}, L.nat_le_refl(Nat.mul(j, 64n)))))
  )

def ln_ge_add_true(+w: Nat, +e: Nat) -> {True{} == Nat.is_ge(Nat.add(w, e), w) : Bool}:
  match w:
    case 0n:
      match e:
        case 0n:
          {==}
        case 1n+p:
          {==}
    case 1n+wp:
      ln_ge_add_true(wp, e)

def ln_or_true_r(b: Bool) -> {Bool.or(b, True{}) == True{} : Bool}:
  match b:
    case True{}: {==}
    case False{}: {==}

def ln_or_not_self(b: Bool) -> {Bool.or(Bool.not(b), b) == True{} : Bool}:
  match b:
    case True{}: {==}
    case False{}: {==}

# promise: a waiter that has waited its maximum wait is due: no request passes it over any more.
law turn_due_after_max_wait:
  for +w: Nat
  for +e: Nat
  for +s: Nat
  for +ms: Nat
  {turn_due(Nat.add(w, e), w, s, ms) == True{} : Bool}

def turn_due_after_max_wait(w, e, s, ms):
  %ln_ge_add_true(w, e) : {Bool.or(_, Nat.is_ge(s, ms)) == True{} : Bool}
  {==}

# promise: a waiter passed over its maximum number of times is due: no request passes it over any more.
law turn_due_after_max_skips:
  for +w: Nat
  for +mw: Nat
  for +ms: Nat
  for +e: Nat
  {turn_due(w, mw, Nat.add(ms, e), ms) == True{} : Bool}

def turn_due_after_max_skips(w, mw, ms, e):
  %ln_ge_add_true(ms, e) : {Bool.or(Nat.is_ge(w, mw), _) == True{} : Bool}
  ln_or_true_r(Nat.is_ge(w, mw))

# promise: a lane session never hands the card's turn back while one of its lanes is busy.
law ln_session_keeps_busy_lanes:
  for +d: Bool
  {ln_session_yields(False{}, d) == False{} : Bool}

def ln_session_keeps_busy_lanes(d):
  {==}

def ln_lt_add_false(+r: Nat, +e: Nat) -> {False{} == Nat.is_lt(Nat.add(r, e), r) : Bool}:
  match r:
    case 0n:
      match e:
        case 0n:
          {==}
        case 1n+p:
          {==}
    case 1n+rp:
      ln_lt_add_false(rp, e)

def ln_lt_succ_add(+w: Nat, +e: Nat) -> {True{} == Nat.is_lt(w, 1n+Nat.add(w, e)) : Bool}:
  match w:
    case 0n:
      {==}
    case 1n+wp:
      ln_lt_succ_add(wp, e)

def ln_and_false_r(b: Bool) -> {Bool.and(b, False{}) == False{} : Bool}:
  match b:
    case True{}: {==}
    case False{}: {==}

# promise: a request never counts as passing over a waiter for the card that arrived after it.
law ln_never_passes_younger:
  for +r: Nat
  for +e: Nat
  {ln_passes_over(Nat.add(r, e), r) == False{} : Bool}

def ln_never_passes_younger(r, e):
  %ln_lt_add_false(r, e) : {_ == False{} : Bool}
  {==}

# promise: a waiter whose turn is due and who arrived before a session's next request blocks its admission.
law ln_due_older_waiter_blocks:
  for +w: Nat
  for +e: Nat
  {ln_admission_blocked(True{}, w, Nat.add(1n+w, e)) == True{} : Bool}

def ln_due_older_waiter_blocks(w, e):
  %ln_lt_succ_add(w, e) : {Bool.and(True{}, _) == True{} : Bool}
  {==}

# promise: a waiter that arrived after a session's next request never blocks its admission.
law ln_younger_waiter_never_blocks:
  for +d: Bool
  for +r: Nat
  for +e: Nat
  {ln_admission_blocked(d, Nat.add(r, e), r) == False{} : Bool}

def ln_younger_waiter_never_blocks(d, r, e):
  %ln_lt_add_false(r, e) : {Bool.and(d, _) == False{} : Bool}
  ln_and_false_r(d)

# promise: a lane session never admits a request that would pass over a waiter whose turn on the card is due.
law ln_next_never_admits_blocked:
  for +i: Bool
  for +w: Bool
  {ln_sm_admits(ln_session_next(i, w, True{})) == False{} : Bool}

def ln_next_never_admits_blocked(i, w):
  match i w:
    case True{} True{}: {==}
    case True{} False{}: {==}
    case False{} True{}: {==}
    case False{} False{}: {==}

# promise: a lane session never hands the card's turn back while one of its lanes is busy.
law ln_next_never_yields_busy:
  for +w: Bool
  for +b: Bool
  {ln_sm_yields(ln_session_next(False{}, w, b)) == False{} : Bool}

def ln_next_never_yields_busy(w, b):
  match w b:
    case True{} True{}: {==}
    case True{} False{}: {==}
    case False{} True{}: {==}
    case False{} False{}: {==}

# promise: a lane session hands the card's turn back only when its next admission would pass over a due waiter.
law ln_next_never_yields_unblocked:
  for +i: Bool
  for +w: Bool
  {ln_sm_yields(ln_session_next(i, w, False{})) == False{} : Bool}

def ln_next_never_yields_unblocked(i, w):
  match i w:
    case True{} True{}: {==}
    case True{} False{}: {==}
    case False{} True{}: {==}
    case False{} False{}: {==}

# promise: a lane session never ends while a request of its model waits.
law ln_next_never_ends_waiting:
  for +i: Bool
  for +b: Bool
  {ln_sm_ends(ln_session_next(i, True{}, b)) == False{} : Bool}

def ln_next_never_ends_waiting(i, b):
  match i b:
    case True{} True{}: {==}
    case True{} False{}: {==}
    case False{} True{}: {==}
    case False{} False{}: {==}

# promise: a lane session with no lane busy and a request waiting admits it or hands the card's turn back; it never sits idle.
law ln_next_idle_moves:
  for +b: Bool
  {ln_sm_waits(ln_session_next(True{}, True{}, b)) == False{} : Bool}

def ln_next_idle_moves(b):
  match b:
    case True{}: {==}
    case False{}: {==}

# promise: a lane session admits a request only when one waits.
law ln_next_admits_only_waiting:
  for +i: Bool
  for +b: Bool
  {ln_sm_admits(ln_session_next(i, False{}, b)) == False{} : Bool}

def ln_next_admits_only_waiting(i, b):
  match i b:
    case True{} True{}: {==}
    case True{} False{}: {==}
    case False{} True{}: {==}
    case False{} False{}: {==}

# promise: a step moves a lane's cursor only over rows the step wrote.
law ln_cursor_never_past_rows:
  for +c: Nat
  for +e: Nat
  for +r: Nat
  {Nat.is_le(ln_lane_cursor_next(c, e, r), Nat.add(c, r)) == True{} : Bool}

def ln_cursor_never_past_rows(c, e, r):
  L.nat_add_le_mono(c, c, Nat.min(e, r), r, L.nat_le_refl(c), L.nat_min_le_r(e, r))

# promise: a step never moves a lane's cursor back.
law ln_cursor_never_back:
  for +c: Nat
  for +e: Nat
  for +r: Nat
  {Nat.is_le(c, ln_lane_cursor_next(c, e, r)) == True{} : Bool}

def ln_cursor_never_back(c, e, r):
  L.nat_add_le_r(c, Nat.min(e, r))

# promise: a lane's next step reads one of its two recurrent-state buffers.
law ln_parity_in_range:
  for +p: Nat
  {Nat.is_le(ln_lane_parity_next(p), 1n) == True{} : Bool}

def ln_parity_in_range(p):
  match p:
    case 0n:
      {==}
    case 1n+q:
      match q:
        case 0n:
          {==}
        case 1n+u:
          {==}

# promise: a lane's next step reads the recurrent-state buffer the step before it wrote, never the one it read.
law ln_parity_alternates:
  for +p: Nat
  {Bool.or(Nat.is_gt(p, 1n), Nat.is_ne(ln_lane_parity_next(p), p)) == True{} : Bool}

def ln_parity_alternates(p):
  match p:
    case 0n:
      {==}
    case 1n+q:
      match q:
        case 0n:
          {==}
        case 1n+u:
          {==}

def ln_lt_add_succ(+c: Nat, +m: Nat) -> {True{} == Nat.is_lt(c, Nat.add(c, 1n+m)) : Bool}:
  match c:
    case 0n:
      {==}
    case 1n+cp:
      ln_lt_add_succ(cp, m)

# promise: a waiter never takes the card's turn from an equally ranked waiter that arrived before it.
law turn_better_strict:
  for +r: Nat
  {turn_better(r, r) == False{} : Bool}

def turn_better_strict(r):
  %ln_gt_refl_false(r) : {_ == False{} : Bool}
  {==}

# promise: a lane session never ends while one of its lanes is busy.
law ln_next_never_ends_busy:
  for +w: Bool
  for +b: Bool
  {ln_sm_ends(ln_session_next(False{}, w, b)) == False{} : Bool}

def ln_next_never_ends_busy(w, b):
  match w b:
    case True{} True{}: {==}
    case True{} False{}: {==}
    case False{} True{}: {==}
    case False{} False{}: {==}

# promise: a lane session with no lane busy never sits holding the card: it ends, admits a request or hands the turn back.
law ln_next_idle_never_waits:
  for +w: Bool
  for +b: Bool
  {ln_sm_waits(ln_session_next(True{}, w, b)) == False{} : Bool}

def ln_next_idle_never_waits(w, b):
  match w b:
    case True{} True{}: {==}
    case True{} False{}: {==}
    case False{} True{}: {==}
    case False{} False{}: {==}

# promise: a step moves a lane's cursor at most over the rows it accepted.
law ln_cursor_never_past_emitted:
  for +c: Nat
  for +e: Nat
  for +r: Nat
  {Nat.is_le(ln_lane_cursor_next(c, e, r), Nat.add(c, e)) == True{} : Bool}

def ln_cursor_never_past_emitted(c, e, r):
  L.nat_add_le_mono(c, c, Nat.min(e, r), e, L.nat_le_refl(c), L.nat_min_le_l(e, r))

# promise: a step that wrote and accepted a row moves the lane's cursor forward.
law ln_cursor_moves_forward:
  for +c: Nat
  for +e: Nat
  for +r: Nat
  {Nat.is_lt(c, ln_lane_cursor_next(c, 1n+e, 1n+r)) == True{} : Bool}

def ln_cursor_moves_forward(c, e, r):
  %ln_lt_add_succ(c, Nat.min(e, r)) : {_ == True{} : Bool}
  {==}

def ln_gt_succ_or(+s: Nat, +c: Nat) -> {Bool.or(Nat.is_gt(s, c), Nat.is_gt(1n+c, s)) == True{} : Bool}:
  match s c:
    case 0n 0n:
      {==}
    case 0n 1n+cp:
      {==}
    case 1n+sp 0n:
      {==}
    case 1n+sp 1n+cp:
      ln_gt_succ_or(sp, cp)

# promise: a lane admitted now is stamped later than every lane stamped before, so routing reads it as the most recently used.
law ln_admit_stamp_latest:
  for +c: Nat
  for +s: Nat
  {Bool.or(Nat.is_gt(s, c), Nat.is_gt(ln_admit_clock(c), s)) == True{} : Bool}

def ln_admit_stamp_latest(c, s):
  ln_gt_succ_or(s, c)

# promise: a waiter whose turn on the card is due takes the turn from every earlier waiter whose turn is not due.
law turn_due_takes_turn:
  for +l1: Bool
  for +l2: Bool
  {turn_better(turn_rank(True{}, l1), turn_rank(False{}, l2)) == True{} : Bool}

def turn_due_takes_turn(l1, l2):
  match l1 l2:
    case True{} True{}: {==}
    case True{} False{}: {==}
    case False{} True{}: {==}
    case False{} False{}: {==}

# promise: no later waiter takes the card's turn from a waiter whose turn is due.
law turn_due_keeps_turn:
  for +d: Bool
  for +l1: Bool
  for +l2: Bool
  {turn_better(turn_rank(d, l1), turn_rank(True{}, l2)) == False{} : Bool}

def turn_due_keeps_turn(d, l1, l2):
  match d l1 l2:
    case True{} True{} True{}: {==}
    case True{} True{} False{}: {==}
    case True{} False{} True{}: {==}
    case True{} False{} False{}: {==}
    case False{} True{} True{}: {==}
    case False{} True{} False{}: {==}
    case False{} False{} True{}: {==}
    case False{} False{} False{}: {==}

def ln_gt_succ_self(+s: Nat) -> {True{} == Nat.is_gt(1n+s, s) : Bool}:
  match s:
    case 0n:
      {==}
    case 1n+p:
      ln_gt_succ_self(p)

# promise: every time a waiter for the card is passed over, it counts toward its limit.
law ln_skips_count_pass:
  for +s: Nat
  {Nat.is_gt(ln_skips_after(s, True{}), s) == True{} : Bool}

def ln_skips_count_pass(s):
  %ln_gt_succ_self(s) : {_ == True{} : Bool}
  {==}

# promise: a waiter's count of times passed over never goes down while it waits.
law ln_skips_never_drop:
  for +s: Nat
  for +p: Bool
  {Nat.is_le(s, ln_skips_after(s, p)) == True{} : Bool}

def ln_skips_never_drop(s, p):
  match p:
    case True{}:
      L.nat_add_le_l(1n, s)
    case False{}:
      L.nat_le_refl(s)

# promise: a waiter that was not passed over is not charged a skip.
law ln_skips_unpassed_kept:
  for +s: Nat
  {Nat.is_le(ln_skips_after(s, False{}), s) == True{} : Bool}

def ln_skips_unpassed_kept(s):
  L.nat_le_refl(s)

# promise: a running lane session counts as at least one active request, so the card is never released under it.
law ln_session_active_counts:
  for +b: Nat
  {Nat.is_le(1n, ln_session_active(b)) == True{} : Bool}

def ln_session_active_counts(b):
  L.nat_max_ge_l(1n, b)

# promise: a running lane session counts at least as many active requests as it has busy lanes.
law ln_session_active_covers_lanes:
  for +b: Nat
  {Nat.is_le(b, ln_session_active(b)) == True{} : Bool}

def ln_session_active_covers_lanes(b):
  L.nat_max_ge_r(1n, b)

def ln_sub_add_ge(+t: Nat, +m: Nat) -> {Nat.is_le(t, Nat.add(Nat.sub(t, m), m)) == True{} : Bool}:
  match t:
    case 0n:
      L.nat_le_zero(Nat.add(Nat.sub(0n, m), m))
    case 1n+tp:
      match m:
        case 0n:
          L.nat_add_le_r(1n+tp, 0n)
        case 1n+mp:
          %Equal.sym(Nat, Nat.add(Nat.sub(tp, mp), 1n+mp), 1n+Nat.add(Nat.sub(tp, mp), mp), L.nat_add_succ_r(Nat.sub(tp, mp), mp)) : {Nat.is_le(1n+tp, _) == True{} : Bool}
          ln_sub_add_ge(tp, mp)

# promise: the device plan counts the caches and recurrent state of every lane.
law ln_arena_counts_lane_caches:
  for +kv: Nat
  for +sp: Nat
  for +n: Nat
  {Nat.is_le(Nat.mul(n, kv), ln_lane_arena_bytes(kv, sp, n)) == True{} : Bool}

def ln_arena_counts_lane_caches(kv, sp, n):
  L.nat_add_le_r(Nat.mul(n, kv), Nat.mul(Nat.sub(n, 1n), sp))

# promise: the device plan counts the speculative step buffers of every lane but the first.
law ln_arena_counts_other_spec:
  for +kv: Nat
  for +sp: Nat
  for +n: Nat
  {Nat.is_le(Nat.mul(Nat.sub(n, 1n), sp), ln_lane_arena_bytes(kv, sp, n)) == True{} : Bool}

def ln_arena_counts_other_spec(kv, sp, n):
  L.nat_add_le_l(Nat.mul(n, kv), Nat.mul(Nat.sub(n, 1n), sp))

# promise: the lane plan check is never given less than the whole device plan.
law ln_plan_check_sees_whole_plan:
  for +t: Nat
  for +n: Nat
  for +lb: Nat
  {Nat.is_le(t, ln_plan_bytes(n, lb, ln_plan_shared(t, n, lb))) == True{} : Bool}

def ln_plan_check_sees_whole_plan(t, n, lb):
  ln_sub_add_ge(t, Nat.mul(n, lb))

# promise: the device plan counts every lane's caches and state and the speculative buffers of every lane but the first, together.
law ln_arena_counts_all:
  for +kv: Nat
  for +sp: Nat
  for +n: Nat
  {Nat.is_le(Nat.add(Nat.mul(n, kv), Nat.mul(Nat.sub(n, 1n), sp)), ln_lane_arena_bytes(kv, sp, n)) == True{} : Bool}

def ln_arena_counts_all(kv, sp, n):
  L.nat_le_refl(Nat.add(Nat.mul(n, kv), Nat.mul(Nat.sub(n, 1n), sp)))

# promise: the device plan counts the kept prefix positions of every lane.
law ln_pfx_counts_every_lane:
  for +p: Nat
  for +s: Nat
  for +n: Nat
  {Nat.is_le(Nat.mul(n, Nat.mul(p, s)), ln_lane_pfx_bytes(p, s, n)) == True{} : Bool}

def ln_pfx_counts_every_lane(p, s, n):
  L.nat_le_refl(Nat.mul(n, Nat.mul(p, s)))

# promise: a load asks the plan for the kept positions of every lane.
law ln_pfx_ask_counts_every_lane:
  for +w: Nat
  for +n: Nat
  {Nat.is_le(Nat.mul(n, w), ln_lane_pfx_ask(w, n)) == True{} : Bool}

def ln_pfx_ask_counts_every_lane(w, n):
  L.nat_le_refl(Nat.mul(n, w))

# promise: the device arena holds both the lanes' caches and state and their kept positions.
law ln_kv_arena_counts_both:
  for +a: Nat
  for +p: Nat
  {Nat.is_le(Nat.add(a, p), ln_kv_arena_total(a, p)) == True{} : Bool}

def ln_kv_arena_counts_both(a, p):
  L.nat_le_refl(Nat.add(a, p))

# promise: an engine with more than one lane never gets a host-RAM tier that is not built for several lanes.
law ln_host_tier_never_with_lanes:
  for +k: Nat
  {ln_host_tier_ok(Nat.add(2n, k), False{}) == False{} : Bool}

def ln_host_tier_never_with_lanes(k):
  {==}

# promise: a lane session's driver never stops while its feed has not ended the session, so no request is left queued with no session.
law ln_after_never_strands:
  for +o: Bool
  for +y: Bool
  {ln_sa_done(ln_session_after(o, y, False{})) == False{} : Bool}

def ln_after_never_strands(o, y):
  match o y:
    case True{} True{}: {==}
    case True{} False{}: {==}
    case False{} True{}: {==}
    case False{} False{}: {==}

# promise: a lane session that handed the card back waits for its next turn.
law ln_after_yield_returns:
  {ln_session_after(True{}, True{}, False{}) == SaAgain{} : SessionAfter}

def ln_after_yield_returns():
  {==}

# promise: a lane session whose feed ended it only stops: it never runs again beside the next session or fails that session's requests.
law ln_after_ended_done:
  for +o: Bool
  for +y: Bool
  {ln_sa_done(ln_session_after(o, y, True{})) == True{} : Bool}

def ln_after_ended_done(o, y):
  {==}

# promise: the activation arena gives every buffer of the batched steps at least the bytes it needs.
law ln_lane_buf_holds_it:
  for +b: Nat
  {Nat.is_le(b, ln_lane_buf_bytes(b)) == True{} : Bool}

def ln_lane_buf_holds_it(b):
  L.nat_le_trans(b, Nat.max(b, 256n), TB.align_up(Nat.max(b, 256n), 256n), L.nat_max_ge_l(b, 256n), TB.align_up_never_shrinks(Nat.max(b, 256n), 256n))


# promise: the plan counts every io scalar of the batched steps.
law ln_lane_io_counts_each:
  for +c: Nat
  for +e: Nat
  {Nat.is_le(Nat.mul(c, e), ln_lane_io_bytes(c, e)) == True{} : Bool}

def ln_lane_io_counts_each(c, e):
  L.nat_mul_le_mono_l(c, e, ln_lane_buf_bytes(e), ln_lane_buf_holds_it(e))

# promise: the batched steps' buffer total counts everything so far and the next buffer as the arena allocates it.
law ln_lane_bufs_add_rounded:
  for +a: Nat
  for +b: Nat
  {Nat.is_le(Nat.add(a, ln_lane_buf_bytes(b)), ln_lane_bufs_add(a, b)) == True{} : Bool}

def ln_lane_bufs_add_rounded(a, b):
  L.nat_le_refl(Nat.add(a, ln_lane_buf_bytes(b)))

# promise: the plan counts every io buffer of the batched steps as the arena allocates it.
law ln_lane_io_counts_rounded:
  for +c: Nat
  for +e: Nat
  {Nat.is_le(Nat.mul(c, ln_lane_buf_bytes(e)), ln_lane_io_bytes(c, e)) == True{} : Bool}

def ln_lane_io_counts_rounded(c, e):
  L.nat_le_refl(Nat.mul(c, ln_lane_buf_bytes(e)))

# promise: a speculative lane takes a batched step only when all the step's rows fit in its context.
law ln_spec_batched_fits:
  for +c: Nat
  for +r: Nat
  for +m: Nat
  {Bool.or(Bool.not(ln_spec_batched(c, r, m)), Nat.is_le(Nat.add(c, r), m)) == True{} : Bool}

def ln_spec_batched_fits(c, r, m):
  ln_or_not_self(Nat.is_le(Nat.add(c, r), m))

# promise: a drafter that has no batched steps never gets lanes.
law ln_other_drafter_no_lanes:
  {ln_drafter_ok(LdOther{}) == False{} : Bool}

def ln_other_drafter_no_lanes():
  {==}

def ln_min_is_input(+a: Nat, +b: Nat) -> {Bool.or(Nat.is_eq(Nat.min(a, b), a), Nat.is_eq(Nat.min(a, b), b)) == True{} : Bool}:
  match a b:
    case 0n _:
      {==}
    case 1n+ap 0n:
      {==}
    case 1n+ap 1n+bp:
      ln_min_is_input(ap, bp)

# promise: lanes step at a draft width that was asked for.
law ln_lane_width_is_asked:
  for +a: Nat
  for +b: Nat
  {Bool.or(Nat.is_eq(ln_lane_width_pick(a, b), a), Nat.is_eq(ln_lane_width_pick(a, b), b)) == True{} : Bool}

def ln_lane_width_is_asked(a, b):
  ln_min_is_input(a, b)

# promise: a load whose drafter verifies its rows in a form the batched speculative steps are not built for never gets lanes.
law ln_unbatched_verify_no_lanes:
  for +d: Bool
  {ln_drafter_ok(ln_lane_drafter_of(True{}, d, False{})) == False{} : Bool}

def ln_unbatched_verify_no_lanes(d):
  match d:
    case True{}: {==}
    case False{}: {==}

# promise: a load with a drafter is never judged as plain decode by the lane rule.
law ln_drafter_never_plain:
  for +d: Bool
  for +b: Bool
  {ln_ld_is_none(ln_lane_drafter_of(True{}, d, b)) == False{} : Bool}

def ln_drafter_never_plain(d, b):
  match d b:
    case True{} True{}: {==}
    case True{} False{}: {==}
    case False{} True{}: {==}
    case False{} False{}: {==}

# promise: a drafter other than DSpine is never judged as DSpine by the lane rule.
law ln_other_never_dspine:
  for +b: Bool
  {ln_ld_is_dspine(ln_lane_drafter_of(True{}, False{}, b)) == False{} : Bool}

def ln_other_never_dspine(b):
  match b:
    case True{}: {==}
    case False{}: {==}

# promise: a load whose drafter verifies its rows in a form the batched speculative steps are not built for never gets lanes, whichever its drafter.
# catches: DFlash2 or MTP always LdBatched, whatever the verify form
law ln_lane_kind_unbatched_no_lanes:
  for +k: DraftKind
  {ln_drafter_ok(ln_lane_kind(True{}, k, False{})) == False{} : Bool}

def ln_lane_kind_unbatched_no_lanes(k):
  match k:
    case DkDSpine{}: {==}
    case DkDFlash2{}: {==}
    case DkMtp{}: {==}
    case DkOther{}: {==}

# promise: a load with a drafter is never judged as plain decode, whichever its drafter.
# catches: an unknown drafter judged as LdNone (plain decode, whose lanes would run without its drafter's state)
law ln_lane_kind_never_plain:
  for +k: DraftKind
  for +b: Bool
  {ln_ld_is_none(ln_lane_kind(True{}, k, b)) == False{} : Bool}

def ln_lane_kind_never_plain(k, b):
  match k b:
    case DkDSpine{} True{}: {==}
    case DkDSpine{} False{}: {==}
    case DkDFlash2{} True{}: {==}
    case DkDFlash2{} False{}: {==}
    case DkMtp{} True{}: {==}
    case DkMtp{} False{}: {==}
    case DkOther{} True{}: {==}
    case DkOther{} False{}: {==}

# promise: a load is judged as DSpine only when its drafter is DSpine.
# catches: an unknown drafter judged as DSpine by the lane rule
law ln_lane_kind_dspine_is_dspine:
  for +h: Bool
  for +k: DraftKind
  for +b: Bool
  {Bool.and(ln_ld_is_dspine(ln_lane_kind(h, k, b)), Bool.not(ln_dk_is_dspine(k))) == False{} : Bool}

def ln_lane_kind_dspine_is_dspine(h, k, b):
  match h k b:
    case True{} DkDSpine{} True{}: {==}
    case True{} DkDSpine{} False{}: {==}
    case True{} DkDFlash2{} True{}: {==}
    case True{} DkDFlash2{} False{}: {==}
    case True{} DkMtp{} True{}: {==}
    case True{} DkMtp{} False{}: {==}
    case True{} DkOther{} True{}: {==}
    case True{} DkOther{} False{}: {==}
    case False{} _ _: {==}

# promise: a load whose drafter is none of those the engine builds batched steps for never gets lanes.
# catches: an unknown drafter judged by its verify form alone, as DFlash2 is
law ln_lane_kind_other_no_lanes:
  for +b: Bool
  {ln_drafter_ok(ln_lane_kind(True{}, DkOther{}, b)) == False{} : Bool}

def ln_lane_kind_other_no_lanes(b):
  match b:
    case True{}: {==}
    case False{}: {==}

# promise: a load without a drafter is judged as plain decode, whatever else is passed.
# catches: every load judged as LdOther
law ln_lane_kind_none_is_plain:
  for +k: DraftKind
  for +b: Bool
  {ln_ld_is_none(ln_lane_kind(False{}, k, b)) == True{} : Bool}

def ln_lane_kind_none_is_plain(k, b):
  {==}

# promise: the lane rule never refuses a load because of its drafter, when the engine builds batched steps for that drafter and it verifies in a batched form.
# catches: every load with a drafter judged as LdOther
law ln_lane_kind_known_gets_lanes:
  for +k: DraftKind
  {Bool.or(Bool.not(ln_dk_has_batched(k)), ln_drafter_ok(ln_lane_kind(True{}, k, True{}))) == True{} : Bool}

def ln_lane_kind_known_gets_lanes(k):
  match k:
    case DkDSpine{}: {==}
    case DkDFlash2{}: {==}
    case DkMtp{}: {==}
    case DkOther{}: {==}

# ============================================================================
# 7. A draft width per lane
# ============================================================================
#
# A speculative lane verifies at the narrow width asked for (`ln_lane_width_pick`), or at the
# wide one when the step's cost model expects more tokens per unit of time from it and its rows
# fit both its context and its state rings. Every slot of a batched step has its own width.

# The widest of two draft widths asked for (folded over every width asked for).
def ln_lane_width_wide(+a: Nat, +b: Nat) -> Nat:
  Nat.max(a, b)

# The verify rows a lane's state rings and step buffers hold: the wide rows when the verify rows
# keep no per-row state copies (`replay`: the rings hold the rows' updates, not states), else the
# narrow rows.
def ln_lane_ring_rows(narrow: Nat, wide: Nat, replay: Bool) -> Nat:
  match replay:
    case True{}:
      wide
    case False{}:
      narrow

# Does a lane go wide in its next step? It expects `gain` more tokens (in thousandths) from the
# wide step; the step costs `delta` more (microseconds) and the batch expects `total` tokens in
# `step` microseconds: wide when `gain / delta` beats the batch's `total / step`
# (cross-multiplied, so a lane that expects nothing more never goes wide).
# rusty-bends: total
def ln_lane_goes_wide(gain: Nat, delta: Nat, total: Nat, step: Nat) -> Bool:
  Nat.is_gt(Nat.mul(gain, step), Nat.mul(delta, total))

# The rows of a lane's next batched step once it is known whether it goes wide (`go`) and whether
# its wide rows fit its state rings (`in_ring`) and its context (`in_ctx`).
def ln_step_rows_of(go: Bool, in_ring: Bool, in_ctx: Bool, narrow: Nat, wide: Nat) -> Nat:
  match go:
    case False{}:
      narrow
    case True{}:
      match in_ring:
        case False{}:
          narrow
        case True{}:
          match in_ctx:
            case False{}:
              narrow
            case True{}:
              wide

# The rows a speculative lane verifies in its next batched step: the wide rows when it goes wide
# (`go`) and they fit its `ring` slots and its context (`cursor + wide <= max_ctx`), else the
# narrow rows.
def ln_lane_step_rows(go: Bool, narrow: Nat, +wide: Nat, ring: Nat, cursor: Nat, max_ctx: Nat) -> Nat:
  ln_step_rows_of(go, Nat.is_le(wide, ring), Nat.is_le(Nat.add(cursor, wide), max_ctx), narrow, wide)

def ln_max_is_input(+a: Nat, +b: Nat) -> {Bool.or(Nat.is_eq(Nat.max(a, b), a), Nat.is_eq(Nat.max(a, b), b)) == True{} : Bool}:
  match a b:
    case 0n _:
      %ln_eq_refl_true(b) : {Bool.or(Nat.is_eq(b, 0n), _) == True{} : Bool}
      ln_or_true_r(Nat.is_eq(b, 0n))
    case 1n+ap 0n:
      %ln_eq_refl_true(ap) : {Bool.or(_, Nat.is_eq(1n+ap, 0n)) == True{} : Bool}
      {==}
    case 1n+ap 1n+bp:
      ln_max_is_input(ap, bp)

def ln_gt_or_le(+a: Nat, +b: Nat) -> {Bool.or(Nat.is_gt(a, b), Nat.is_le(a, b)) == True{} : Bool}:
  match a b:
    case 0n 0n:
      {==}
    case 0n 1n+bp:
      {==}
    case 1n+ap 0n:
      {==}
    case 1n+ap 1n+bp:
      ln_gt_or_le(ap, bp)

# promise: the widest draft width a lane may verify at is one that was asked for.
law ln_lane_width_wide_is_asked:
  for +a: Nat
  for +b: Nat
  {Bool.or(Nat.is_eq(ln_lane_width_wide(a, b), a), Nat.is_eq(ln_lane_width_wide(a, b), b)) == True{} : Bool}

def ln_lane_width_wide_is_asked(a, b):
  ln_max_is_input(a, b)

# promise: a lane's state rings hold the rows of one of the widths it may verify at.
law ln_lane_ring_rows_is_asked:
  for +n: Nat
  for +w: Nat
  for +r: Bool
  {Bool.or(Nat.is_eq(ln_lane_ring_rows(n, w, r), n), Nat.is_eq(ln_lane_ring_rows(n, w, r), w)) == True{} : Bool}

def ln_lane_ring_rows_is_asked(n, w, r):
  match r:
    case True{}:
      %ln_eq_refl_true(w) : {Bool.or(Nat.is_eq(w, n), _) == True{} : Bool}
      ln_or_true_r(Nat.is_eq(w, n))
    case False{}:
      %ln_eq_refl_true(n) : {Bool.or(_, Nat.is_eq(n, w)) == True{} : Bool}
      {==}

# promise: a lane that expects no more tokens from the wide step never goes wide.
law ln_goes_wide_needs_gain:
  for +d: Nat
  for +t: Nat
  for +s: Nat
  {ln_lane_goes_wide(0n, d, t, s) == False{} : Bool}

def ln_zero_never_gt(+x: Nat) -> {Nat.is_gt(0n, x) == False{} : Bool}:
  match x:
    case 0n:
      {==}
    case 1n+p:
      {==}

def ln_goes_wide_needs_gain(d, t, s):
  ln_zero_never_gt(Nat.mul(d, t))

def ln_rows_asked_aux(g: Bool, b: Bool, x: Bool, +n: Nat, +w: Nat) -> {Bool.or(Nat.is_eq(ln_step_rows_of(g, b, x, n, w), n), Nat.is_eq(ln_step_rows_of(g, b, x, n, w), w)) == True{} : Bool}:
  match g b x:
    case False{} _ _:
      %ln_eq_refl_true(n) : {Bool.or(_, Nat.is_eq(n, w)) == True{} : Bool}
      {==}
    case True{} False{} _:
      %ln_eq_refl_true(n) : {Bool.or(_, Nat.is_eq(n, w)) == True{} : Bool}
      {==}
    case True{} True{} False{}:
      %ln_eq_refl_true(n) : {Bool.or(_, Nat.is_eq(n, w)) == True{} : Bool}
      {==}
    case True{} True{} True{}:
      %ln_eq_refl_true(w) : {Bool.or(Nat.is_eq(w, n), _) == True{} : Bool}
      ln_or_true_r(Nat.is_eq(w, n))

# promise: a lane verifies at the narrow or at the wide width asked for, never at another.
law ln_step_rows_is_asked:
  for +g: Bool
  for +n: Nat
  for +w: Nat
  for +r: Nat
  for +c: Nat
  for +m: Nat
  {Bool.or(Nat.is_eq(ln_lane_step_rows(g, n, w, r, c, m), n), Nat.is_eq(ln_lane_step_rows(g, n, w, r, c, m), w)) == True{} : Bool}

def ln_step_rows_is_asked(g, n, w, r, c, m):
  ln_rows_asked_aux(g, Nat.is_le(w, r), Nat.is_le(Nat.add(c, w), m), n, w)

def ln_rows_ring_aux(g: Bool, +n: Nat, +w: Nat, +r: Nat, b: Bool, x: Bool, e: {b == Nat.is_le(w, r) : Bool}) -> {Bool.or(Nat.is_gt(n, r), Nat.is_le(ln_step_rows_of(g, b, x, n, w), r)) == True{} : Bool}:
  match g:
    case False{}:
      ln_gt_or_le(n, r)
    case True{}:
      match b:
        case False{}:
          ln_gt_or_le(n, r)
        case True{}:
          match x:
            case False{}:
              ln_gt_or_le(n, r)
            case True{}:
              %e : {Bool.or(Nat.is_gt(n, r), _) == True{} : Bool}
              ln_or_true_r(Nat.is_gt(n, r))

# promise: a lane never verifies more rows in a batched step than its state rings hold, whenever its narrow rows fit them.
law ln_step_rows_in_ring:
  for +g: Bool
  for +n: Nat
  for +w: Nat
  for +r: Nat
  for +c: Nat
  for +m: Nat
  {Bool.or(Nat.is_gt(n, r), Nat.is_le(ln_lane_step_rows(g, n, w, r, c, m), r)) == True{} : Bool}

def ln_step_rows_in_ring(g, n, w, r, c, m):
  ln_rows_ring_aux(g, n, w, r, Nat.is_le(w, r), Nat.is_le(Nat.add(c, w), m), {==})

def ln_rows_ctx_aux(g: Bool, +n: Nat, +w: Nat, +c: Nat, +m: Nat, b: Bool, x: Bool, e: {x == Nat.is_le(Nat.add(c, w), m) : Bool}) -> {Bool.or(Nat.is_gt(Nat.add(c, n), m), Nat.is_le(Nat.add(c, ln_step_rows_of(g, b, x, n, w)), m)) == True{} : Bool}:
  match g:
    case False{}:
      ln_gt_or_le(Nat.add(c, n), m)
    case True{}:
      match b:
        case False{}:
          ln_gt_or_le(Nat.add(c, n), m)
        case True{}:
          match x:
            case False{}:
              ln_gt_or_le(Nat.add(c, n), m)
            case True{}:
              %e : {Bool.or(Nat.is_gt(Nat.add(c, n), m), _) == True{} : Bool}
              ln_or_true_r(Nat.is_gt(Nat.add(c, n), m))

# promise: a lane never verifies rows past the end of its context in a batched step, whenever its narrow rows fit it.
law ln_step_rows_in_ctx:
  for +g: Bool
  for +n: Nat
  for +w: Nat
  for +r: Nat
  for +c: Nat
  for +m: Nat
  {Bool.or(Nat.is_gt(Nat.add(c, n), m), Nat.is_le(Nat.add(c, ln_lane_step_rows(g, n, w, r, c, m)), m)) == True{} : Bool}

def ln_step_rows_in_ctx(g, n, w, r, c, m):
  ln_rows_ctx_aux(g, n, w, c, m, Nat.is_le(w, r), Nat.is_le(Nat.add(c, w), m), {==})

# promise: a lane not chosen to go wide verifies at the narrow width.
law ln_step_rows_unchosen_narrow:
  for +n: Nat
  for +w: Nat
  for +r: Nat
  for +c: Nat
  for +m: Nat
  {ln_lane_step_rows(False{}, n, w, r, c, m) == n : Nat}

def ln_step_rows_unchosen_narrow(n, w, r, c, m):
  {==}

def ln_wide_held_of(fits: Bool, narrow: Nat, wide: Nat) -> Nat:
  match fits:
    case True{}:
      wide
    case False{}:
      narrow

# The widest draft width a lane may verify at, of the narrow and wide widths asked, when its state
# rings hold `ring` rows: the wide width when its rows (`wide + 1`) fit them, else the narrow one.
def ln_lane_wide_held(narrow: Nat, +wide: Nat, ring: Nat) -> Nat:
  ln_wide_held_of(Nat.is_le(Nat.add(wide, 1n), ring), narrow, wide)

def ln_held_ring_aux(+n: Nat, +w: Nat, +r: Nat, b: Bool, e: {b == Nat.is_le(Nat.add(w, 1n), r) : Bool}) -> {Bool.or(Nat.is_gt(Nat.add(n, 1n), r), Nat.is_le(Nat.add(ln_wide_held_of(b, n, w), 1n), r)) == True{} : Bool}:
  match b:
    case True{}:
      %e : {Bool.or(Nat.is_gt(Nat.add(n, 1n), r), _) == True{} : Bool}
      ln_or_true_r(Nat.is_gt(Nat.add(n, 1n), r))
    case False{}:
      ln_gt_or_le(Nat.add(n, 1n), r)

# promise: a lane is never given a draft width whose verify rows its state rings cannot hold, whenever they hold the narrow width's.
law ln_wide_held_in_ring:
  for +n: Nat
  for +w: Nat
  for +r: Nat
  {Bool.or(Nat.is_gt(Nat.add(n, 1n), r), Nat.is_le(Nat.add(ln_lane_wide_held(n, w, r), 1n), r)) == True{} : Bool}

def ln_wide_held_in_ring(n, w, r):
  ln_held_ring_aux(n, w, r, Nat.is_le(Nat.add(w, 1n), r), {==})

def ln_held_asked_aux(b: Bool, +n: Nat, +w: Nat) -> {Bool.or(Nat.is_eq(ln_wide_held_of(b, n, w), n), Nat.is_eq(ln_wide_held_of(b, n, w), w)) == True{} : Bool}:
  match b:
    case True{}:
      %ln_eq_refl_true(w) : {Bool.or(Nat.is_eq(w, n), _) == True{} : Bool}
      ln_or_true_r(Nat.is_eq(w, n))
    case False{}:
      %ln_eq_refl_true(n) : {Bool.or(_, Nat.is_eq(n, w)) == True{} : Bool}
      {==}

# promise: the widest width a lane is given is one of the widths asked for.
law ln_wide_held_is_asked:
  for +n: Nat
  for +w: Nat
  for +r: Nat
  {Bool.or(Nat.is_eq(ln_lane_wide_held(n, w, r), n), Nat.is_eq(ln_lane_wide_held(n, w, r), w)) == True{} : Bool}

def ln_wide_held_is_asked(n, w, r):
  ln_held_asked_aux(Nat.is_le(Nat.add(w, 1n), r), n, w)

# ============================================================================
# 8. A lane step queued ahead
# ============================================================================
#
# A speculative step's inputs (ids, cursor, accepted row) are written by the step before it on
# the card, so the next step can be queued while one runs. It covers the same lanes, at most the
# rows the step in flight can add further on.

# May the next step of a group of speculative lanes be queued ahead of the step in flight? Only
# while no request waits for a lane (`waiting`), when the group is every decoding lane and its
# lanes are the step in flight's (`same`), and when every lane's next rows fit its context at the
# furthest cursor the step in flight can leave it at (`fits`).
def ln_queue_ahead(waiting: Bool, same: Bool, fits: Bool) -> Bool:
  Bool.and(Bool.not(waiting), Bool.and(same, fits))

# Does the step queued ahead land before the lanes are released (rather than run on)? When the
# request of one of its lanes ended in the step before it (`ended`).
def ln_ahead_lands(ended: Bool) -> Bool:
  match ended:
    case True{}:
      True{}
    case False{}:
      False{}

# promise: no step is queued ahead for lanes whose next rows might not fit their context.
law ln_queue_ahead_fits:
  for +w: Bool
  for +s: Bool
  {ln_queue_ahead(w, s, False{}) == False{} : Bool}

def ln_queue_ahead_fits(w, s):
  match w s:
    case True{} _: {==}
    case False{} True{}: {==}
    case False{} False{}: {==}

# promise: a step queued ahead for a group that changed is never kept.
law ln_queue_ahead_same:
  for +w: Bool
  for +f: Bool
  {ln_queue_ahead(w, False{}, f) == False{} : Bool}

def ln_queue_ahead_same(w, f):
  match w:
    case True{}: {==}
    case False{}: {==}

# promise: a lane whose request ended is never released while a step queued ahead still covers it.
law ln_ahead_lands_when_ended:
  {ln_ahead_lands(True{}) == True{} : Bool}

def ln_ahead_lands_when_ended():
  {==}

# ============================================================================
# 9. The verify form of a lanes load
# ============================================================================

# The forms of a speculative step's DeltaNet verify rows: a state copy per row (checkpoint), the
# rows' updates replayed onto the start state (replay), or the opt-in MME form, which may leave
# the K=0 stream at a near-tie.
type VerifyForm is Data:
  VfCheckpoint{}
  VfReplay{}
  VfMme{}

def ln_vf_is_mme(f: VerifyForm) -> Bool:
  match f:
    case VfCheckpoint{}: False{}
    case VfReplay{}: False{}
    case VfMme{}: True{}

def ln_verify_pick(asked: Bool, many: Bool, form: VerifyForm) -> VerifyForm:
  match asked:
    case True{}:
      form
    case False{}:
      match many:
        case True{}:
          VfReplay{}
        case False{}:
          form

# The form of a load's verify rows: the one asked for (`asked`: `form` was named), else for a
# load of several lanes (`lanes`) the replay form (its rings keep the rows' updates instead of a
# state per row: less memory, and room for a width of its own per lane), else the default `form`.
def ln_lane_verify(asked: Bool, form: VerifyForm, lanes: Nat) -> VerifyForm:
  ln_verify_pick(asked, Nat.is_gt(lanes, 1n), form)

# promise: a verify form that was asked for is the one a load takes.
law ln_lane_verify_keeps_asked:
  for f: VerifyForm
  for +n: Nat
  {ln_lane_verify(True{}, f, n) == f : VerifyForm}

def ln_lane_verify_keeps_asked(f, n):
  {==}

def ln_verify_mme_aux(a: Bool, m: Bool, +f: VerifyForm) -> {Bool.or(Bool.not(ln_vf_is_mme(ln_verify_pick(a, m, f))), ln_vf_is_mme(f)) == True{} : Bool}:
  match a:
    case True{}:
      ln_or_not_self(ln_vf_is_mme(f))
    case False{}:
      match m:
        case True{}:
          {==}
        case False{}:
          ln_or_not_self(ln_vf_is_mme(f))

# promise: a load's verify rows never take the MME form (which may leave the K=0 stream) unless that form was the one given.
law ln_lane_verify_mme_only_given:
  for +a: Bool
  for +f: VerifyForm
  for +n: Nat
  {Bool.or(Bool.not(ln_vf_is_mme(ln_lane_verify(a, f, n))), ln_vf_is_mme(f)) == True{} : Bool}

def ln_lane_verify_mme_only_given(a, f, n):
  ln_verify_mme_aux(a, Nat.is_gt(n, 1n), f)

# ============================================================================
# 10. The calls of the DeltaNet output norm in a batched step
# ============================================================================
#
# The output norm of a batched step's DeltaNet layers runs over consecutive slots' rows, in calls
# of at most `limit` rows (the rows the kernel's decode build takes). Slots are taken in order; a
# slot opens a new call when its rows would take the open call (`acc` rows so far) past the limit.

# Does a slot of `w` rows open a new call, after the open call took `acc` rows?
def ln_post_call_opens(acc: Nat, w: Nat, limit: Nat) -> Bool:
  Nat.is_gt(Nat.add(acc, w), limit)

def ln_post_call_rows_of(opens: Bool, acc: Nat, w: Nat) -> Nat:
  match opens:
    case True{}:
      w
    case False{}:
      Nat.add(acc, w)

# The rows of the call a slot of `w` rows lands in, after the open call took `acc`.
def ln_post_call_rows(+acc: Nat, +w: Nat, limit: Nat) -> Nat:
  ln_post_call_rows_of(ln_post_call_opens(acc, w, limit), acc, w)

# promise: a slot joins the open call of the output norm only when the call's rows stay within the limit.
law ln_post_call_joins_within:
  for +a: Nat
  for +w: Nat
  for +l: Nat
  {Bool.or(ln_post_call_opens(a, w, l), Nat.is_le(Nat.add(a, w), l)) == True{} : Bool}

def ln_post_call_joins_within(a, w, l):
  ln_gt_or_le(Nat.add(a, w), l)

def ln_post_rows_aux(+a: Nat, +w: Nat, +l: Nat, b: Bool, e: {b == Nat.is_gt(Nat.add(a, w), l) : Bool}) -> {Bool.or(Nat.is_gt(Nat.add(a, w), l), Nat.is_le(ln_post_call_rows_of(b, a, w), l)) == True{} : Bool}:
  match b:
    case True{}:
      %e : {Bool.or(_, Nat.is_le(w, l)) == True{} : Bool}
      {==}
    case False{}:
      ln_gt_or_le(Nat.add(a, w), l)

# promise: a call of the output norm that a slot joined never holds more rows than the limit.
law ln_post_call_rows_within:
  for +a: Nat
  for +w: Nat
  for +l: Nat
  {Bool.or(ln_post_call_opens(a, w, l), Nat.is_le(ln_post_call_rows(a, w, l), l)) == True{} : Bool}

def ln_post_call_rows_within(a, w, l):
  ln_post_rows_aux(a, w, l, Nat.is_gt(Nat.add(a, w), l), {==})

def ln_post_opens_aux(b: Bool, +a: Nat, +w: Nat) -> {Bool.or(Bool.not(b), Nat.is_eq(ln_post_call_rows_of(b, a, w), w)) == True{} : Bool}:
  match b:
    case True{}:
      %ln_eq_refl_true(w) : {Bool.or(False{}, _) == True{} : Bool}
      {==}
    case False{}:
      {==}

# promise: a call of the output norm that a slot opens holds exactly that slot's rows.
law ln_post_call_opens_with_slot:
  for +a: Nat
  for +w: Nat
  for +l: Nat
  {Bool.or(Bool.not(ln_post_call_opens(a, w, l)), Nat.is_eq(ln_post_call_rows(a, w, l), w)) == True{} : Bool}

def ln_post_call_opens_with_slot(a, w, l):
  ln_post_opens_aux(Nat.is_gt(Nat.add(a, w), l), a, w)

def ln_post_joins_aux(b: Bool, +a: Nat, +w: Nat) -> {Bool.or(b, Nat.is_eq(ln_post_call_rows_of(b, a, w), Nat.add(a, w))) == True{} : Bool}:
  match b:
    case True{}:
      {==}
    case False{}:
      %ln_eq_refl_true(Nat.add(a, w)) : {Bool.or(False{}, _) == True{} : Bool}
      {==}

# promise: a slot that joins a call of the output norm adds exactly its rows to it (every slot's rows are in exactly one call).
law ln_post_call_joins_adds_slot:
  for +a: Nat
  for +w: Nat
  for +l: Nat
  {Bool.or(ln_post_call_opens(a, w, l), Nat.is_eq(ln_post_call_rows(a, w, l), Nat.add(a, w))) == True{} : Bool}

def ln_post_call_joins_adds_slot(a, w, l):
  ln_post_joins_aux(Nat.is_gt(Nat.add(a, w), l), a, w)

# ============================================================================
# 11. The measurements of the width model
# ============================================================================
#
# A lane session's width model times each batched launch on the device. A launch with no wide
# slot measures the narrow step of its shape; one with `wide` wide slots measures the extra time
# of a wide slot against the narrow step of the same shape, once that is known. A slot count with
# no measured extra time borrows a measured count's: the measured counts are visited in
# increasing order, and `ln_cost_takes(b, c, best)` says whether count `c`'s measurement replaces
# the one of count `best` chosen so far for `b` slots (today: the nearest count, the smaller one
# on a tie).

# Does a launch with `wide` wide slots measure the narrow step of its shape?
def ln_cost_measures_narrow(wide: Nat) -> Bool:
  Nat.is_eq(wide, 0n)

# promise: a launch with a wide slot is never taken as the time of the narrow step.
law ln_cost_narrow_has_no_wide:
  for +w: Nat
  {ln_cost_measures_narrow(1n+w) == False{} : Bool}

def ln_cost_narrow_has_no_wide(w):
  {==}

# Does a launch with `wide` wide slots measure a wide slot's extra time (`narrow_known`: the
# narrow step of its shape was measured)?
def ln_cost_measures_extra(narrow_known: Bool, wide: Nat) -> Bool:
  Bool.and(narrow_known, Nat.is_gt(wide, 0n))

# promise: a wide slot's extra time is measured only against a measured narrow step of the same shape.
law ln_cost_extra_needs_narrow:
  for +w: Nat
  {ln_cost_measures_extra(False{}, w) == False{} : Bool}

def ln_cost_extra_needs_narrow(w):
  {==}

# promise: a launch with no wide slot never measures a wide slot's extra time (nothing to divide by).
law ln_cost_extra_needs_wide:
  for +k: Bool
  {ln_cost_measures_extra(k, 0n) == False{} : Bool}

def ln_cost_extra_needs_wide(k):
  match k:
    case True{}:
      {==}
    case False{}:
      {==}

# The distance between slot counts `b` and `c`.
def ln_cost_dist(+b: Nat, +c: Nat) -> Nat:
  Nat.add(Nat.sub(b, c), Nat.sub(c, b))

def ln_cost_takes_of(own_best: Bool, own_c: Bool, nearer: Bool) -> Bool:
  match own_best:
    case True{}:
      False{}
    case False{}:
      match own_c:
        case True{}:
          True{}
        case False{}:
          nearer

# Does the measured extra time of `c` slots replace the one of `best` slots, chosen so far, as
# the estimate for `b` slots?
def ln_cost_takes(+b: Nat, +c: Nat, +best: Nat) -> Bool:
  ln_cost_takes_of(Nat.is_eq(best, b), Nat.is_eq(c, b), Nat.is_lt(ln_cost_dist(b, c), ln_cost_dist(b, best)))

# promise: a slot count's own measured extra time is never replaced by another slot count's.
law ln_cost_own_kept:
  for +b: Nat
  for +c: Nat
  {ln_cost_takes(b, c, b) == False{} : Bool}

def ln_cost_own_kept(b, c):
  %ln_eq_refl_true(b) : {ln_cost_takes_of(_, Nat.is_eq(c, b), Nat.is_lt(ln_cost_dist(b, c), ln_cost_dist(b, b))) == False{} : Bool}
  {==}

def ln_cost_own_aux(x: Bool, n: Bool) -> {ln_cost_takes_of(x, True{}, n) == Bool.not(x) : Bool}:
  match x:
    case True{}:
      {==}
    case False{}:
      {==}

# promise: a slot count's own measured extra time replaces the one of any other slot count.
law ln_cost_own_taken:
  for +b: Nat
  for +c: Nat
  {ln_cost_takes(b, b, c) == Bool.not(Nat.is_eq(c, b)) : Bool}

def ln_cost_own_taken(b, c):
  %ln_eq_refl_true(b) : {ln_cost_takes_of(Nat.is_eq(c, b), _, Nat.is_lt(ln_cost_dist(b, b), ln_cost_dist(b, c))) == Bool.not(Nat.is_eq(c, b)) : Bool}
  ln_cost_own_aux(Nat.is_eq(c, b), Nat.is_lt(ln_cost_dist(b, b), ln_cost_dist(b, c)))

# ============================================================================
# 12. Lanes sharing the host-RAM tier
# ============================================================================
#
# With `--cache-ram`, every lane keeps its own record of which of its device tiles still equal an
# entry of the one store, and whether its drafter rings equal an entry's. Any lane may rewrite an
# entry; every write raises the entry's write count (`ln_tier_write_count`). A lane trusts its
# record of an entry only at the write count it recorded it at (`mine`); a later write by another
# lane (`now`) voids it.

# May a lane trust its record of an entry it recorded at write count `mine`, now at `now`?
def ln_tier_record_trusted(mine: Nat, now: Nat) -> Bool:
  Nat.is_eq(mine, now)

# promise: a lane never trusts its record of a host-RAM entry that was written again after it recorded it.
law ln_tier_record_void_after_write:
  for +m: Nat
  for +e: Nat
  {ln_tier_record_trusted(m, Nat.add(m, 1n+e)) == False{} : Bool}

def ln_tier_record_void_after_write(m, e):
  match m:
    case 0n:
      {==}
    case 1n+p:
      ln_tier_record_void_after_write(p, e)

# The write count of an entry after one more write into it, from its count `now`.
def ln_tier_write_count(now: Nat) -> Nat:
  1n+now

# promise: a write into a host-RAM entry voids every lane's record of the entry taken before it.
law ln_tier_write_voids_earlier:
  for +m: Nat
  for +e: Nat
  {ln_tier_record_trusted(m, ln_tier_write_count(Nat.add(m, e))) == False{} : Bool}

def ln_tier_write_voids_earlier(m, e):
  match m:
    case 0n:
      {==}
    case 1n+p:
      ln_tier_write_voids_earlier(p, e)

# ============================================================================
# 13. The width model over a load
# ============================================================================
#
# A wide slot's extra time is measured only by launches that have a wide slot (section 11). A
# slot count whose estimate came out high keeps its lanes narrow, and then nothing measures it
# again. So the model counts its launches (`ln_cost_clock_next`) and keeps, with each extra-time
# estimate, the launch that last measured it: an estimate not measured again within `limit`
# launches is dropped. The count then borrows another count's estimate again, or none, and a
# lane that expects more from the wide step tries it, which measures the estimate afresh.
#
# A lane's wide rows can also take a batched step past the chunk count of its narrow step: every
# slot of that step then reads one more power of two of K/V chunks. The wide step's cost counts
# those chunks too: the narrow step's time at the larger chunk count less the one at the smaller,
# once measured. A lane never goes wide into chunks whose cost is not known: the narrow steps
# measure it as the lanes' cursors pass the boundary, so trying it would teach nothing.

# Is an extra-time estimate measured in launch `at` kept at launch `now`, when estimates stand
# `limit` launches without being measured again?
def ln_cost_kept(now: Nat, at: Nat, limit: Nat) -> Bool:
  Nat.is_lt(Nat.sub(now, at), limit)

# promise: an extra-time estimate measured in the launch just counted is kept, whenever estimates are kept at all.
law ln_cost_kept_fresh:
  for +n: Nat
  for +l: Nat
  {ln_cost_kept(n, n, 1n+l) == True{} : Bool}

def ln_cost_kept_fresh(n, l):
  match n:
    case 0n:
      {==}
    case 1n+p:
      ln_cost_kept_fresh(p, l)

# promise: an extra-time estimate not measured again for `limit` launches is dropped, so its slot count's lanes can try the wide step again.
law ln_cost_dropped_when_old:
  for +a: Nat
  for +l: Nat
  for +k: Nat
  {ln_cost_kept(Nat.add(a, Nat.add(l, k)), a, l) == False{} : Bool}

def ln_cost_dropped_when_old(a, l, k):
  match a:
    case 0n:
      %Equal.sym(Nat, Nat.sub(Nat.add(l, k), 0n), Nat.add(l, k), L.nat_sub_zero_r(Nat.add(l, k))) : {Nat.is_lt(_, l) == False{} : Bool}
      %ln_lt_add_false(l, k) : {_ == False{} : Bool}
      {==}
    case 1n+p:
      ln_cost_dropped_when_old(p, l, k)

# The width model's launch count after one more launch, from `now` (the clock estimates are
# stamped with).
# rusty-bends: total
def ln_cost_clock_next(now: Nat) -> Nat:
  Nat.add(now, 1n)

def ln_gt_add_one(+n: Nat) -> {True{} == Nat.is_gt(Nat.add(n, 1n), n) : Bool}:
  match n:
    case 0n:
      {==}
    case 1n+p:
      ln_gt_add_one(p)

# promise: every launch moves the width model's clock forward, so an extra-time estimate not measured again grows older until it is dropped.
law ln_cost_clock_moves:
  for +n: Nat
  {Nat.is_gt(ln_cost_clock_next(n), n) == True{} : Bool}

def ln_cost_clock_moves(n):
  %ln_gt_add_one(n) : {_ == True{} : Bool}
  {==}

# The extra time of a lane's wide step (microseconds), or not known.
type WideCost is Data:
  WcKnown{us: Nat}
  WcUnknown{}

def ln_wide_cost_of(grows: Bool, known: Bool, +extra: Nat, +chunk: Nat) -> WideCost:
  match grows:
    case False{}:
      WcKnown{extra}
    case True{}:
      match known:
        case True{}:
          WcKnown{Nat.add(extra, chunk)}
        case False{}:
          WcUnknown{}

# The extra time of a lane's wide step: its wide slot's `extra` time and, when its wide rows take
# the step from the `narrow` chunk count of the narrow step to `wide` chunks, the extra time of
# those chunks (`chunk`, when `known`: the narrow step at `wide` chunks was measured).
# rusty-bends: total
def ln_wide_cost(+extra: Nat, narrow: Nat, wide: Nat, known: Bool, +chunk: Nat) -> WideCost:
  ln_wide_cost_of(Nat.is_gt(wide, narrow), known, extra, chunk)

# Does a lane go wide in its next step, at the extra time `cost` of its wide step (the comparison
# of `ln_lane_goes_wide`)? Never at a cost the model does not know.
# rusty-bends: total
def ln_lane_goes_wide_at(gain: Nat, cost: WideCost, total: Nat, step: Nat) -> Bool:
  match cost:
    case WcKnown{us}:
      ln_lane_goes_wide(gain, us, total, step)
    case WcUnknown{}:
      False{}

# Does `cost` count at least `us` microseconds? (A cost the model does not know is never counted
# as less: no lane goes wide at it.)
def ln_wide_cost_covers(cost: WideCost, us: Nat) -> Bool:
  match cost:
    case WcKnown{x}:
      Nat.is_le(us, x)
    case WcUnknown{}:
      True{}

# promise: a lane never goes wide into K/V chunks whose cost the model has not measured.
law ln_wide_unknown_chunk_narrow:
  for +g: Nat
  for +e: Nat
  for +n: Nat
  for +d: Nat
  for +c: Nat
  for +t: Nat
  for +s: Nat
  {ln_lane_goes_wide_at(g, ln_wide_cost(e, n, 1n+Nat.add(n, d), False{}, c), t, s) == False{} : Bool}

def ln_wide_unknown_chunk_narrow(g, e, n, d, c, t, s):
  %ln_gt_succ_add(n, d) : {ln_lane_goes_wide_at(g, ln_wide_cost_of(_, False{}, e, c), t, s) == False{} : Bool}
  {==}

# promise: a wide step that takes a batched step into more K/V chunks is never costed below those chunks' measured time.
law ln_wide_cost_counts_chunk:
  for +e: Nat
  for +n: Nat
  for +d: Nat
  for +c: Nat
  {ln_wide_cost_covers(ln_wide_cost(e, n, 1n+Nat.add(n, d), True{}, c), c) == True{} : Bool}

def ln_wide_cost_counts_chunk(e, n, d, c):
  %ln_gt_succ_add(n, d) : {ln_wide_cost_covers(ln_wide_cost_of(_, True{}, e, c), c) == True{} : Bool}
  L.nat_add_le_l(e, c)

def ln_wide_extra_aux(g: Bool, k: Bool, +e: Nat, +c: Nat) -> {ln_wide_cost_covers(ln_wide_cost_of(g, k, e, c), e) == True{} : Bool}:
  match g:
    case False{}:
      L.nat_le_refl(e)
    case True{}:
      match k:
        case True{}:
          L.nat_add_le_r(e, c)
        case False{}:
          {==}

# promise: a lane's wide step is never costed below its wide slot's extra time.
law ln_wide_cost_counts_extra:
  for +e: Nat
  for +n: Nat
  for +w: Nat
  for +k: Bool
  for +c: Nat
  {ln_wide_cost_covers(ln_wide_cost(e, n, w, k, c), e) == True{} : Bool}

def ln_wide_cost_counts_extra(e, n, w, k, c):
  ln_wide_extra_aux(Nat.is_gt(w, n), k, e, c)

# promise: a lane that expects no more tokens from the wide step never goes wide, whatever its wide step costs.
law ln_goes_wide_at_needs_gain:
  for w: WideCost
  for +t: Nat
  for +s: Nat
  {ln_lane_goes_wide_at(0n, w, t, s) == False{} : Bool}

def ln_goes_wide_at_needs_gain(w, t, s):
  match w:
    case WcKnown{us}:
      ln_zero_never_gt(Nat.mul(us, t))
    case WcUnknown{}:
      {==}

# ============================================================================
# 14. The counts the command line accepts
# ============================================================================
#
# `--parallel N` asks for N lanes, at most `max` (the most the batched step graphs are built for);
# `--prefix-cache N` for N kept prefix positions, at most `max` (a lane plan multiplies them by
# the lanes and the slot size in checked arithmetic). The parse refuses any other count with a
# message, before anything is loaded; the shell only reads the number and words the message.

# Does the command line accept a count of `n` lanes, of at most `max`?
def ln_lanes_arg_ok(+n: Nat, max: Nat) -> Bool:
  Bool.and(Nat.is_gt(n, 0n), Nat.is_le(n, max))

# Does the command line accept `n` kept prefix positions, of at most `max`?
def ln_prefix_arg_ok(+n: Nat, max: Nat) -> Bool:
  Nat.is_le(n, max)

def ln_le_add_succ_false(+m: Nat, +k: Nat) -> {False{} == Nat.is_le(Nat.add(m, 1n+k), m) : Bool}:
  match m:
    case 0n:
      {==}
    case 1n+mp:
      ln_le_add_succ_false(mp, k)

# promise: the command line never accepts a count of zero lanes.
law ln_lanes_arg_never_zero:
  for +m: Nat
  {ln_lanes_arg_ok(0n, m) == False{} : Bool}

def ln_lanes_arg_never_zero(m):
  {==}

# promise: the command line never accepts more lanes than the batched steps are built for.
law ln_lanes_arg_within_max:
  for +m: Nat
  for +k: Nat
  {ln_lanes_arg_ok(Nat.add(m, 1n+k), m) == False{} : Bool}

def ln_lanes_arg_within_max(m, k):
  match m:
    case 0n:
      {==}
    case 1n+mp:
      %ln_le_add_succ_false(mp, k) : {_ == False{} : Bool}
      {==}

def ln_min_eq_aux(+m: Nat, +n: Nat) -> {Bool.or(Bool.not(Nat.is_le(n, m)), Nat.is_eq(Nat.min(m, n), n)) == True{} : Bool}:
  match m n:
    case 0n 0n:
      {==}
    case 0n 1n+np:
      {==}
    case 1n+mp 0n:
      {==}
    case 1n+mp 1n+np:
      ln_min_eq_aux(mp, np)

# promise: a lane count the command line accepts is the count a model whose engine and drafter have batched steps is served with.
law ln_lanes_arg_served_as_asked:
  for +n: Nat
  for +m: Nat
  {Bool.or(Bool.not(ln_lanes_arg_ok(n, m)), Nat.is_eq(ln_served_lanes(n, m, True{}), n)) == True{} : Bool}

def ln_lanes_arg_served_as_asked(n, m):
  match n m:
    case 0n _:
      {==}
    case 1n+np 0n:
      {==}
    case 1n+np 1n+mp:
      ln_min_eq_aux(mp, np)

# promise: the command line never accepts more kept prefix positions than its bound.
law ln_prefix_arg_within_max:
  for +m: Nat
  for +k: Nat
  {ln_prefix_arg_ok(Nat.add(m, 1n+k), m) == False{} : Bool}

def ln_prefix_arg_within_max(m, k):
  %ln_le_add_succ_false(m, k) : {_ == False{} : Bool}
  {==}

# promise: activation arena buffer sizing always rounds up to a multiple of ln_arena_unit()
# catches: ln_lane_buf_bytes returns Nat.max(bytes, ln_arena_unit()) without aligning
law ln_lane_buf_aligned:
  for +b: Nat
  {Nat.mod(ln_lane_buf_bytes(b), ln_arena_unit()) == 0n : Nat}

def ln_lane_buf_aligned(b):
  TB.align_up_is_multiple(Nat.max(b, ln_arena_unit()), 255n)

# ============================================================================
# 15. The drafts of a speculative lane step
# ============================================================================
#
# A speculative step verifies `rows` rows: the row of its last token and `rows - 1` drafts. It
# emits `emitted` tokens: the drafts it kept, then one token of its own. The lane's width policy
# learns its acceptance from these two counts (`WidthPolicy::observe`), and `lane_rows_of` reads
# that estimate to choose between the narrow and the wide launch, so they are verified here. The
# request's running totals of them are report-only and stay in the shell.

# The drafts a step of `rows` verify rows verified.
def ln_step_drafted(rows: Nat) -> Nat:
  Nat.sub(rows, 1n)

# The drafts a step of `rows` verify rows kept, when it emitted `emitted` tokens.
def ln_step_kept(rows: Nat, emitted: Nat) -> Nat:
  Nat.min(Nat.sub(emitted, 1n), Nat.sub(rows, 1n))

# promise: a speculative step never counts more kept drafts than drafts it verified.
# catches: ln_step_kept returns Nat.sub(emitted, 1n), trusting the accept kernel's count past the drafts
law ln_step_kept_within_drafted:
  for +r: Nat
  for +e: Nat
  {Nat.is_le(ln_step_kept(r, e), ln_step_drafted(r)) == True{} : Bool}

def ln_step_kept_within_drafted(r, e):
  L.nat_min_le_r(Nat.sub(e, 1n), Nat.sub(r, 1n))

# promise: a speculative step that emitted tokens counts fewer kept drafts than tokens it emitted, so its own last token is never a kept draft.
# catches: ln_step_kept returns Nat.min(emitted, Nat.sub(rows, 1n)), counting the step's own token
law ln_step_kept_not_bonus:
  for +r: Nat
  for +e: Nat
  {Nat.is_lt(ln_step_kept(r, 1n+e), 1n+e) == True{} : Bool}

def ln_step_kept_not_bonus(r, e):
  match e:
    case 0n:
      {==}
    case 1n+ep:
      L.nat_le_lt_trans(Nat.min(1n+ep, Nat.sub(r, 1n)), 1n+ep, 1n+1n+ep, L.nat_min_le_l(1n+ep, Nat.sub(r, 1n)), L.nat_lt_succ_self(1n+ep))

# promise: a speculative step of at least one row counts fewer drafts than rows it verified, so the row of its last token is never a draft.
# catches: ln_step_drafted returns rows, counting the row of the last token as a draft
law ln_step_drafted_within_rows:
  for +r: Nat
  {Nat.is_lt(ln_step_drafted(1n+r), 1n+r) == True{} : Bool}

def ln_step_drafted_within_rows(r):
  match r:
    case 0n:
      {==}
    case 1n+rp:
      L.nat_lt_succ_self(1n+rp)

# A step that emitted 1 + e tokens out of 1 + rp rows either emitted more than it verified, or kept
# at least e drafts.
def ln_step_kept_aux(+e: Nat, +rp: Nat) -> {Bool.or(Nat.is_gt(e, rp), Nat.is_ge(Nat.min(e, rp), e)) == True{} : Bool}:
  match e rp:
    case 0n 0n:
      {==}
    case 0n 1n+q:
      {==}
    case 1n+ep 0n:
      {==}
    case 1n+ep 1n+q:
      ln_step_kept_aux(ep, q)

# `ln_step_kept_aux` as `ln_step_kept` leaves it: `Nat.sub(x, 0n)` only reduces on a constructor.
def ln_step_kept_sub_aux(+e: Nat, +rp: Nat) -> {Bool.or(Nat.is_gt(e, rp), Nat.is_ge(Nat.min(Nat.sub(e, 0n), Nat.sub(rp, 0n)), e)) == True{} : Bool}:
  match e rp:
    case 0n 0n:
      {==}
    case 0n 1n+q:
      {==}
    case 1n+ep 0n:
      {==}
    case 1n+ep 1n+q:
      ln_step_kept_aux(ep, q)

# promise: a speculative step that emitted no more tokens than it verified rows counts every token before its own as a kept draft.
# catches: ln_step_kept returns 0n, so the width policy sees no draft ever kept
law ln_step_kept_counts_every_draft:
  for +r: Nat
  for +e: Nat
  {Bool.or(Nat.is_gt(1n+e, r), Nat.is_ge(ln_step_kept(r, 1n+e), e)) == True{} : Bool}

def ln_step_kept_counts_every_draft(r, e):
  match r:
    case 0n:
      {==}
    case 1n+rp:
      ln_step_kept_sub_aux(e, rp)

# ============================================================================
# 16. A lane's prompt rows from another lane
# ============================================================================
#
# A request admitted into a lane may take over the start of its prompt from another lane that
# holds it (the choices of one chat request share their prompt): the K/V rows of the whole tiles
# up to a position that lane kept, and the recurrent state it kept there, are copied on the card,
# and the request's prefill resumes there. Resuming at a kept position after whole tiles is the
# prefix-reuse rule (`prefix_reuse.bend`): the tiles left are the same recipes on the same rows a
# cold prefill runs, so the stream is the one a cold prefill gives.

# Does lane `src` (in state `s`), whose prefill of this prompt would resume at `offer`, give a
# request more than the `have` rows it takes over already? A lane whose prefill is running is
# never copied from (its kept positions are being written).
def ln_fork_takes(+s: LaneState, +have: Nat, +offer: Nat) -> Bool:
  match s:
    case LnPrefill{}:
      False{}
    case _:
      Nat.is_gt(offer, have)

# The whole tiles of `tile` rows a fork of `rows` rows copies.
def ln_fork_tiles(+rows: Nat, +tile: Nat) -> Nat:
  Nat.div(rows, tile)

# o > h and o <= h never hold together.
def ln_fork_gt_le_false(+o: Nat, +h: Nat) -> {Bool.and(Nat.is_gt(o, h), Nat.is_le(o, h)) == False{} : Bool}:
  match o h:
    case 0n 0n:
      {==}
    case 0n 1n+hp:
      {==}
    case 1n+op 0n:
      {==}
    case 1n+op 1n+hp:
      ln_fork_gt_le_false(op, hp)

def ln_fork_ge_refl(+k: Nat) -> {Nat.is_ge(k, k) == True{} : Bool}:
  match k:
    case 0n:
      {==}
    case 1n+kp:
      ln_fork_ge_refl(kp)

# promise: a request never copies rows from another lane unless that gives it more of its prompt than it takes over already.
# catches: ln_fork_takes compares Nat.is_ge(offer, have), copying when the lane already holds as much
law ln_fork_needs_gain:
  for +s: LaneState
  for +h: Nat
  for +o: Nat
  {Bool.and(ln_fork_takes(s, h, o), Nat.is_le(o, h)) == False{} : Bool}

def ln_fork_needs_gain(s, h, o):
  match s:
    case LnFree{}:
      ln_fork_gt_le_false(o, h)
    case LnPrefill{}:
      {==}
    case LnDecode{}:
      ln_fork_gt_le_false(o, h)
    case LnDrain{}:
      ln_fork_gt_le_false(o, h)

# promise: a lane whose prefill is running is never copied from.
# catches: ln_fork_takes returns Nat.is_gt(offer, have) for a lane in prefill, copying kept positions still being written
law ln_fork_never_from_prefill:
  for +h: Nat
  for +o: Nat
  {ln_fork_takes(LnPrefill{}, h, o) == False{} : Bool}

def ln_fork_never_from_prefill(h, o):
  {==}

# promise: a fork never copies rows past the position it resumes at.
# catches: ln_fork_tiles rounds up (Nat.div(rows + tile - 1, tile)), copying a tile the other lane's kept position does not cover
law ln_fork_tiles_within:
  for +r: Nat
  for +tp: Nat
  {Nat.is_le(Nat.mul(ln_fork_tiles(r, 1n+tp), 1n+tp), r) == True{} : Bool}

def ln_fork_tiles_within(r, tp):
  L.nat_align_down_le(r, tp)

# promise: a fork of a position after whole tiles copies every one of those tiles.
# catches: ln_fork_tiles returns Nat.sub(Nat.div(rows, tile), 1n), leaving a kept tile's rows behind
law ln_fork_tiles_cover:
  for +k: Nat
  for +tp: Nat
  {Nat.is_ge(ln_fork_tiles(Nat.mul(k, 1n+tp), 1n+tp), k) == True{} : Bool}

def ln_fork_tiles_cover(k, tp):
  %L.nat_div_mul(k, tp) : {Nat.is_ge(Nat.div(Nat.mul(k, 1n+tp), 1n+tp), _) == True{} : Bool}
  ln_fork_ge_refl(Nat.div(Nat.mul(k, 1n+tp), 1n+tp))

# May lane `src` be the one a request on lane `dst` takes the start of its prompt from? `same`:
# `src` is `dst` itself; `s`: the state of `src`; `have`: the rows the request takes over already
# (by itself, or from a lane looked at before); `offer`: where the table of `src` would resume the
# prompt; `held`: the rows of the prompt `src` holds the tokens of; `kept`: `src` keeps the
# recurrent state at the end of the whole tiles `offer` covers (`ln_fork_tiles`). A lane is never
# its own source (its table may describe rows the request's reset just zeroed), and a source holds
# the tokens and the state of every row it gives.
def ln_fork_source(+same: Bool, +s: LaneState, +have: Nat, +offer: Nat, +tile: Nat, +held: Nat, +kept: Bool) -> Bool:
  match same:
    case True{}:
      False{}
    case False{}:
      match kept:
        case False{}:
          False{}
        case True{}:
          Bool.and(ln_fork_takes(s, have, offer), Nat.is_le(PR.pc_boundary(ln_fork_tiles(offer, tile), tile), held))

# a <= b and b < a never hold together, whatever comes before them.
def ln_fork_le_lt_false(+a: Nat, +b: Nat) -> {Bool.and(Nat.is_le(a, b), Nat.is_lt(b, a)) == False{} : Bool}:
  match a b:
    case 0n 0n:
      {==}
    case 0n 1n+bp:
      {==}
    case 1n+ap 0n:
      {==}
    case 1n+ap 1n+bp:
      ln_fork_le_lt_false(ap, bp)

def ln_fork_and_le_lt_false(+c: Bool, +a: Nat, +b: Nat) -> {Bool.and(Bool.and(c, Nat.is_le(a, b)), Nat.is_lt(b, a)) == False{} : Bool}:
  match c:
    case True{}:
      ln_fork_le_lt_false(a, b)
    case False{}:
      {==}

# (c and x) and not c is false.
def ln_fork_and_not_false(+c: Bool, +x: Bool) -> {Bool.and(Bool.and(c, x), Bool.not(c)) == False{} : Bool}:
  match c x:
    case True{} True{}:
      {==}
    case True{} False{}:
      {==}
    case False{} True{}:
      {==}
    case False{} False{}:
      {==}

# promise: a request never takes the start of its prompt from its own lane.
# catches: ln_fork_source ignores `same`, so a lane whose rows its reset just zeroed copies them onto themselves and claims them valid
law ln_fork_source_never_self:
  for +s: LaneState
  for +h: Nat
  for +o: Nat
  for +t: Nat
  for +hl: Nat
  for +k: Bool
  {ln_fork_source(True{}, s, h, o, t, hl, k) == False{} : Bool}

def ln_fork_source_never_self(s, h, o, t, hl, k):
  {==}

# promise: a lane is chosen as the source only when the lane fork rule (ln_fork_takes) takes it.
# catches: ln_fork_source drops ln_fork_takes, copying from a lane in prefill or one that gives nothing more
law ln_fork_source_takes:
  for +f: Bool
  for +s: LaneState
  for +h: Nat
  for +o: Nat
  for +t: Nat
  for +hl: Nat
  for +k: Bool
  {Bool.and(ln_fork_source(f, s, h, o, t, hl, k), Bool.not(ln_fork_takes(s, h, o))) == False{} : Bool}

def ln_fork_source_takes(f, s, h, o, t, hl, k):
  match f:
    case True{}:
      {==}
    case False{}:
      match k:
        case True{}:
          ln_fork_and_not_false(ln_fork_takes(s, h, o), Nat.is_le(PR.pc_boundary(ln_fork_tiles(o, t), t), hl))
        case False{}:
          {==}

# promise: a source holds the tokens of every row the fork copies from it.
# catches: ln_fork_source drops the held-rows check, so a fork copies rows whose tokens the other lane no longer holds
law ln_fork_source_covers:
  for +f: Bool
  for +s: LaneState
  for +h: Nat
  for +o: Nat
  for +t: Nat
  for +hl: Nat
  for +k: Bool
  {Bool.and(ln_fork_source(f, s, h, o, t, hl, k), Nat.is_lt(hl, PR.pc_boundary(ln_fork_tiles(o, t), t))) == False{} : Bool}

def ln_fork_source_covers(f, s, h, o, t, hl, k):
  match f:
    case True{}:
      {==}
    case False{}:
      match k:
        case True{}:
          ln_fork_and_le_lt_false(ln_fork_takes(s, h, o), PR.pc_boundary(ln_fork_tiles(o, t), t), hl)
        case False{}:
          {==}

# promise: a source keeps the recurrent state at the position the fork resumes at.
# catches: ln_fork_source ignores `kept`, so a fork resumes after rows without the state their prefill left
law ln_fork_source_kept:
  for +f: Bool
  for +s: LaneState
  for +h: Nat
  for +o: Nat
  for +t: Nat
  for +hl: Nat
  {ln_fork_source(f, s, h, o, t, hl, False{}) == False{} : Bool}

def ln_fork_source_kept(f, s, h, o, t, hl):
  match f:
    case True{}:
      {==}
    case False{}:
      {==}

# The fork decision the shell calls: lane `src` may be the source (`ln_fork_source`), and the
# copy is at least `min_tiles` whole tiles (`ln_fork_tiles`). `min_tiles` is the shell's
# profitability threshold: a copy of fewer tiles is left to the prefill, which gives the same
# stream (the prefix-reuse rule), so the threshold changes speed only.
def ln_fork_pick(+same: Bool, +s: LaneState, +have: Nat, +offer: Nat, +tile: Nat, +held: Nat, +kept: Bool, +min_tiles: Nat) -> Bool:
  Bool.and(ln_fork_source(same, s, have, offer, tile, held, kept), Nat.is_ge(ln_fork_tiles(offer, tile), min_tiles))

# a >= b and a < b never hold together, whatever comes before them.
def ln_fork_ge_lt_false(+a: Nat, +b: Nat) -> {Bool.and(Nat.is_ge(a, b), Nat.is_lt(a, b)) == False{} : Bool}:
  match a b:
    case 0n 0n:
      {==}
    case 0n 1n+bp:
      {==}
    case 1n+ap 0n:
      {==}
    case 1n+ap 1n+bp:
      ln_fork_ge_lt_false(ap, bp)

def ln_fork_and_ge_lt_false(+c: Bool, +a: Nat, +b: Nat) -> {Bool.and(Bool.and(c, Nat.is_ge(a, b)), Nat.is_lt(a, b)) == False{} : Bool}:
  match c:
    case True{}:
      ln_fork_ge_lt_false(a, b)
    case False{}:
      {==}

# a < b or a >= b.
def ln_fork_lt_or_ge(+a: Nat, +b: Nat) -> {Bool.or(Nat.is_lt(a, b), Nat.is_ge(a, b)) == True{} : Bool}:
  match a b:
    case 0n 0n:
      {==}
    case 0n 1n+bp:
      {==}
    case 1n+ap 0n:
      {==}
    case 1n+ap 1n+bp:
      ln_fork_lt_or_ge(ap, bp)

# a < m or (r <= r and a >= m).
def ln_fork_pick_some_aux(+a: Nat, +m: Nat, +r: Nat) -> {Bool.or(Nat.is_lt(a, m), Bool.and(Nat.is_le(r, r), Nat.is_ge(a, m))) == True{} : Bool}:
  %Equal.sym(Bool, Nat.is_le(r, r), True{}, L.nat_le_refl(r)) : {Bool.or(Nat.is_lt(a, m), Bool.and(_, Nat.is_ge(a, m))) == True{} : Bool}
  ln_fork_lt_or_ge(a, m)

# promise: a lane is chosen as the source only when it may be the source (ln_fork_source), so every safety law of ln_fork_source holds for the choice.
# catches: ln_fork_pick drops ln_fork_source and checks only the tile count, copying from its own lane or one in prefill
law ln_fork_pick_within_source:
  for +f: Bool
  for +s: LaneState
  for +h: Nat
  for +o: Nat
  for +t: Nat
  for +hl: Nat
  for +k: Bool
  for +m: Nat
  {Bool.and(ln_fork_pick(f, s, h, o, t, hl, k, m), Bool.not(ln_fork_source(f, s, h, o, t, hl, k))) == False{} : Bool}

def ln_fork_pick_within_source(f, s, h, o, t, hl, k, m):
  ln_fork_and_not_false(ln_fork_source(f, s, h, o, t, hl, k), Nat.is_ge(ln_fork_tiles(o, t), m))

# promise: a fork that would copy fewer whole tiles than the shell's minimum is declined.
# catches: ln_fork_pick ignores min_tiles, so a threshold the shell sets never takes effect
law ln_fork_pick_below_min:
  for +f: Bool
  for +s: LaneState
  for +h: Nat
  for +o: Nat
  for +t: Nat
  for +hl: Nat
  for +k: Bool
  for +m: Nat
  {Bool.and(ln_fork_pick(f, s, h, o, t, hl, k, m), Nat.is_lt(ln_fork_tiles(o, t), m)) == False{} : Bool}

def ln_fork_pick_below_min(f, s, h, o, t, hl, k, m):
  ln_fork_and_ge_lt_false(ln_fork_source(f, s, h, o, t, hl, k), ln_fork_tiles(o, t), m)

# promise: a request that holds nothing of its prompt takes an offer of at least one whole tile, and at least the shell's minimum, from another decoding lane that holds those rows and keeps the state there.
# catches: ln_fork_source returns False{} for every lane, so the choices of a request all prefill the whole prompt
# The offer and the held rows are whole tiles (at least one), and an offer below the minimum is exempt, so a threshold on small copies stays allowed.
law ln_fork_pick_some:
  for +k: Nat
  for +tp: Nat
  for +m: Nat
  {Bool.or(Nat.is_lt(1n+k, m), ln_fork_pick(False{}, LnDecode{}, 0n, Nat.mul(1n+k, 1n+tp), 1n+tp, Nat.mul(1n+k, 1n+tp), True{}, m)) == True{} : Bool}

def ln_fork_pick_some(k, tp, m):
  %Equal.sym(Nat, Nat.div(Nat.mul(1n+k, 1n+tp), 1n+tp), 1n+k, L.nat_div_mul(1n+k, tp)) : {Bool.or(Nat.is_lt(1n+k, m), Bool.and(Bool.and(Nat.is_gt(Nat.mul(1n+k, 1n+tp), 0n), Nat.is_le(Nat.mul(_, 1n+tp), Nat.mul(1n+k, 1n+tp))), Nat.is_ge(_, m))) == True{} : Bool}
  ln_fork_pick_some_aux(1n+k, m, Nat.mul(1n+k, 1n+tp))

# ============================================================================
# 9. The packed rows of a batched step
# ============================================================================
# A batched step keeps its slots' rows side by side in one tensor, slot by slot, and splits it
# back into the slots' parts; a split's parts fill their tensor without a gap.

# Where a slot's rows end in the packed tensor: they start at `start` and there are `rows`. The
# packed tensor of several slots ends where its last slot does.
def ln_pack_end(start: Nat, rows: Nat) -> Nat:
  Nat.add(start, rows)

def ln_pack_and_not(b: Bool) -> {Bool.and(b, Bool.not(b)) == False{} : Bool}:
  match b:
    case True{}: {==}
    case False{}: {==}

# promise: every row of a slot lies inside the packed tensor, whatever slots come before it
# catches: the packed rows are the widest slot's alone (Nat.max(start, rows)): a later slot's rows lie past the tensor
law ln_pack_end_holds_rows:
  for +s: Nat
  for +r: Nat
  for +i: Nat
  {Bool.and(Nat.is_lt(i, r), Bool.not(Nat.is_lt(Nat.add(s, i), ln_pack_end(s, r)))) == False{} : Bool}

def ln_pack_end_holds_rows(s, r, i):
  match s:
    case 0n: ln_pack_and_not(Nat.is_lt(i, r))
    case 1n+sp: ln_pack_end_holds_rows(sp, r, i)

# promise: a slot never ends before it starts, so a slot without rows takes none back from the slots before it
# catches: the end is the slot's own row count alone (rows): the next slot starts inside an earlier one
law ln_pack_end_apart:
  for +s: Nat
  for +r: Nat
  {Nat.is_le(s, ln_pack_end(s, r)) == True{} : Bool}

def ln_pack_end_apart(s, r):
  L.nat_add_le_r(s, r)

# promise: a slot's part of the packed tensor has exactly the slot's rows, so the parts fill the tensor
# catches: one row of padding per slot (Nat.add(start, 1n+rows)): the parts of the split no longer fill the tensor
law ln_pack_end_no_gap:
  for +s: Nat
  for +r: Nat
  {Nat.sub(ln_pack_end(s, r), s) == r : Nat}

def ln_pack_end_no_gap(s, r):
  L.nat_add_sub_cancel_l(s, r)

# promise: a mixture-of-experts load with an unsupported drafter (`LdOther{}`) never gets lanes.
# catches: LdOther{} allowed in ln_moe_drafter_ok
law ln_moe_other_drafter_refused:
  for +a: Bool
  for +r: Bool
  for +c: Bool
  for +b: Bool
  {ln_moe_lanes_ok(True{}, a, r, c, b, LdOther{}) == False{} : Bool}

def ln_moe_other_drafter_refused(a, r, c, b):
  match a c b:
    case False{} False{} _:
      {==}
    case False{} True{} False{}:
      {==}
    case False{} True{} True{}:
      {==}
    case True{} False{} _:
      {==}
    case True{} True{} False{}:
      {==}
    case True{} True{} True{}:
      {==}

# promise: a mixture-of-experts load whose request opts out (`asked = False{}`) never gets lanes, regardless of expert form, cache, or drafter.
# catches: asked ignored in ln_moe_lanes_ok (returns True{} when opted out)
law ln_moe_opt_out_refused:
  for +r: Bool
  for +c: Bool
  for +b: Bool
  for +d: LaneDrafter
  {ln_moe_lanes_ok(True{}, False{}, r, c, b, d) == False{} : Bool}

def ln_moe_opt_out_refused(r, c, b, d):
  match c b:
    case False{} False{}:
      {==}
    case False{} True{}:
      {==}
    case True{} False{}:
      {==}
    case True{} True{}:
      {==}

# ============================================================================
# 10. Per-lane decoder M-RoPE for concurrent vision decode
# ============================================================================
#
# When concurrent lanes each hold their own decoder M-RoPE (`rope_c` / `rope_s`) tables
# (`shares_decode_rope == False`), image requests do not mutate a shared decode RoPE table and
# can admit and decode concurrently across parallel lanes (`ln_vision_exclusive`).
# Lane 0 reuses the base tables (`rope_c`, `rope_s`), while lanes `1..n` allocate one pair of
# arena-aligned RoPE tables per extra lane (`ln_lane_rope_bytes`).

# Does a request carrying `has_images` need exclusive access across the engine's lanes when the
# engine's vision path `shares_decode_rope`? Only image requests on shared-RoPE engines run alone.
def ln_vision_exclusive(has_images: Bool, shares_decode_rope: Bool) -> Bool:
  Bool.and(has_images, shares_decode_rope)

# Whether a model's vision path shares mutable decode RoPE tables across lanes:
# true whenever a vision tower is loaded (`has_vision`) without private per-lane RoPE (`per_lane_rope`).
def ln_vision_shares_rope(has_vision: Bool, per_lane_rope: Bool) -> Bool:
  Bool.and(has_vision, Bool.not(per_lane_rope))

# Extra HBM bytes allocated for per-lane decoder M-RoPE tables (`rope_c` and `rope_s`, each
# rounded up to the arena unit) across extra lanes `1..n` when `has_vision` is true.
def ln_lane_rope_bytes(has_vision: Bool, table_bytes: Nat, +n: Nat) -> Nat:
  match has_vision:
    case True{}:
      Nat.mul(Nat.sub(n, 1n), Nat.mul(2n, ln_lane_buf_bytes(table_bytes)))
    case False{}:
      0n

# Whether multi-lane decode gives each lane its own decoder M-RoPE tables (`s{j}_rope_c` /
# `s{j}_rope_s`): enabled only when running multiple lanes with `n >= min_lanes`, with vision, and
# when the model uses a decoder `rope_c` table.
def ln_use_per_lane_rope(+n: Nat, +min_lanes: Nat, has_vision: Bool, has_rope: Bool) -> Bool:
  Bool.and(Nat.is_gt(n, 1n), Bool.and(Nat.is_ge(n, min_lanes), Bool.and(has_vision, has_rope)))

# promise: a text-only request never requires exclusive lane access even when decode RoPE is shared.
# catches: ln_vision_exclusive returns shares_decode_rope directly, making text requests exclusive on shared-RoPE engines
law ln_vision_exclusive_text_never:
  for sh: Bool
  {ln_vision_exclusive(False{}, sh) == False{} : Bool}

def ln_vision_exclusive_text_never(sh):
  {==}

# promise: a request on an engine whose lanes keep private decode RoPE never forces lane exclusivity, permitting concurrent vision.
# catches: ln_vision_exclusive returns has_images directly, blocking concurrent vision despite per-lane RoPE tables
law ln_vision_exclusive_private_rope_concurrent:
  for img: Bool
  {ln_vision_exclusive(img, False{}) == False{} : Bool}

def ln_vision_exclusive_private_rope_concurrent(img):
  match img:
    case True{}: {==}
    case False{}: {==}

# promise: an image request on an engine whose decode RoPE is shared across lanes is always exclusive so concurrent lanes cannot corrupt its M-RoPE rows.
# catches: ln_vision_exclusive returns False{} unconditionally, allowing concurrent requests to corrupt shared decode RoPE
law ln_vision_exclusive_shared_rope_blocks:
  {ln_vision_exclusive(True{}, True{}) == True{} : Bool}

def ln_vision_exclusive_shared_rope_blocks():
  {==}

# promise: a loaded vision path without private per-lane decode RoPE always reports shared decode RoPE so image requests stay exclusive.
# harm: concurrent lanes mutate shared decode RoPE tables while decoding an image request.
# catches: ln_vision_shares_rope returns False{} unconditionally or returns per_lane_rope directly
law ln_vision_shared_rope_when_no_per_lane:
  {ln_vision_shares_rope(True{}, False{}) == True{} : Bool}

def ln_vision_shared_rope_when_no_per_lane():
  {==}

# promise: a loaded vision path with private per-lane decode RoPE does not report shared decode RoPE, keeping concurrent vision reachable.
# catches: ln_vision_shares_rope ignores per_lane_rope and returns has_vision directly (or returns True{} unconditionally)
law ln_vision_per_lane_rope_not_shared:
  {ln_vision_shares_rope(True{}, True{}) == False{} : Bool}

def ln_vision_per_lane_rope_not_shared():
  {==}

# promise: a load without per-lane vision allocates zero extra RoPE bytes across lanes.
# catches: ln_lane_rope_bytes ignores has_vision and allocates extra RoPE tables for text-only loads
law ln_lane_rope_bytes_zero_without_vision:
  for +tb: Nat
  for +n: Nat
  {ln_lane_rope_bytes(False{}, tb, n) == 0n : Nat}

def ln_lane_rope_bytes_zero_without_vision(tb, n):
  {==}

# promise: a load with at most one lane allocates zero extra RoPE bytes because lane 0 reuses the base engine's tables.
# catches: ln_lane_rope_bytes multiplies by n instead of Nat.sub(n, 1n), double-charging lane 0
law ln_lane_rope_bytes_zero_within_one_lane:
  for +v: Bool
  for +tb: Nat
  for +n: Nat
  {Bool.or(Nat.is_gt(n, 1n), Nat.is_eq(ln_lane_rope_bytes(v, tb, n), 0n)) == True{} : Bool}

def ln_lane_rope_bytes_zero_within_one_lane(v, tb, n):
  match v:
    case False{}:
      match n:
        case 0n: {==}
        case 1n: {==}
        case 1n+1n+_: {==}
    case True{}:
      match n:
        case 0n: {==}
        case 1n: {==}
        case 1n+1n+_: {==}

# promise: when per-lane vision is enabled, planned extra RoPE bytes cover two separately arena-aligned RoPE tables (cos and sin) for every extra lane (1..n).
# catches: ln_lane_rope_bytes drops the factor of 2 or rounds the combined table sum once instead of aligning each table allocation separately
law ln_lane_rope_bytes_covers_extra_lanes:
  for +tb: Nat
  for +n: Nat
  {Nat.is_le(Nat.mul(Nat.sub(n, 1n), Nat.mul(2n, ln_lane_buf_bytes(tb))), ln_lane_rope_bytes(True{}, tb, n)) == True{} : Bool}

def ln_lane_rope_bytes_covers_extra_lanes(tb, n):
  L.nat_le_refl(Nat.mul(Nat.sub(n, 1n), Nat.mul(2n, ln_lane_buf_bytes(tb))))

def ln_lane_buf_mul_256(+tb: Nat) -> {Nat.mul(Nat.div(ln_lane_buf_bytes(tb), 256n), 256n) == ln_lane_buf_bytes(tb) : Nat}:
  +buf = {ln_lane_buf_bytes(tb) : Nat}
  %L.nat_add_zero_r(Nat.mul(Nat.div(buf, 256n), 256n)) : {_ == buf : Nat}
  %ln_lane_buf_aligned(tb) : {Nat.add(Nat.mul(Nat.div(buf, 256n), 256n), _) == buf : Nat}
  L.nat_div_mod_r(buf, 255n)

def ln_rope_aligned_aux(+k: Nat, +tb: Nat) -> {Nat.mod(Nat.mul(k, Nat.mul(2n, ln_lane_buf_bytes(tb))), 256n) == 0n : Nat}:
  +buf = {ln_lane_buf_bytes(tb) : Nat}
  +q = {Nat.div(buf, 256n) : Nat}
  %L.nat_mul_comm(buf, 2n) : {Nat.mod(Nat.mul(k, _), 256n) == 0n : Nat}
  %ln_lane_buf_mul_256(tb) : {Nat.mod(Nat.mul(k, Nat.mul(_, 2n)), 256n) == 0n : Nat}
  %L.nat_mul_comm(2n, Nat.mul(q, 256n)) : {Nat.mod(Nat.mul(k, _), 256n) == 0n : Nat}
  %L.nat_mul_assoc(2n, q, 256n) : {Nat.mod(Nat.mul(k, _), 256n) == 0n : Nat}
  %L.nat_mul_assoc(k, Nat.mul(2n, q), 256n) : {Nat.mod(_, 256n) == 0n : Nat}
  L.nat_mod_mul(Nat.mul(k, Nat.mul(2n, q)), 255n)

# promise: extra per-lane RoPE bytes are always a multiple of the activation arena allocation unit.
# catches: ln_lane_rope_bytes skips arena alignment (uses table_bytes directly instead of ln_lane_buf_bytes)
law ln_lane_rope_bytes_aligned:
  for +v: Bool
  for +tb: Nat
  for +n: Nat
  {Nat.mod(ln_lane_rope_bytes(v, tb, n), ln_arena_unit()) == 0n : Nat}

def ln_lane_rope_bytes_aligned(v, tb, n):
  match v:
    case False{}:
      {==}
    case True{}:
      ln_rope_aligned_aux(Nat.sub(n, 1n), tb)

# promise: when per-lane vision is enabled, planned extra RoPE bytes never exceed the sum of the two arena-aligned RoPE tables (`cos` and `sin`, `ln_lane_buf_bytes`) for each extra lane `1..n`.
# catches: ln_lane_rope_bytes charges an extra arena unit per extra lane when already aligned, charges n lanes instead of n - 1, or adds a third table
law ln_lane_rope_bytes_within_aligned_sum:
  for +tb: Nat
  for +n: Nat
  {Nat.is_le(ln_lane_rope_bytes(True{}, tb, n), Nat.mul(Nat.sub(n, 1n), Nat.mul(2n, ln_lane_buf_bytes(tb)))) == True{} : Bool}

def ln_lane_rope_bytes_within_aligned_sum(tb, n):
  L.nat_le_refl(Nat.mul(Nat.sub(n, 1n), Nat.mul(2n, ln_lane_buf_bytes(tb))))

def ln_rope_and_false_r(b: Bool) -> {Bool.and(b, False{}) == False{} : Bool}:
  match b:
    case True{}: {==}
    case False{}: {==}

def ln_per_lane_rope_below_min_go(ge: Bool, v: Bool, r: Bool) -> {Bool.or(ge, Bool.not(Bool.and(ge, Bool.and(v, r)))) == True{} : Bool}:
  match ge v r:
    case False{} _ _: {==}
    case True{} _ _: {==}

# promise: single-lane loads never allocate private per-lane decoder RoPE tables.
# catches: ln_use_per_lane_rope uses Nat.is_ge(n, 1n) or omits the multi-lane check
law ln_per_lane_rope_single_lane_off:
  for +n: Nat
  for +m: Nat
  for v: Bool
  for r: Bool
  {Bool.or(Nat.is_gt(n, 1n), Bool.not(ln_use_per_lane_rope(n, m, v, r))) == True{} : Bool}

def ln_per_lane_rope_single_lane_off(n, m, v, r):
  match n:
    case 0n: {==}
    case 1n: {==}
    case 1n+1n+_: {==}

# promise: loads without vision never enable private per-lane decoder RoPE tables.
# catches: ln_use_per_lane_rope ignores has_vision and allocates per-lane RoPE on text-only loads
law ln_per_lane_rope_needs_vision:
  for +n: Nat
  for +m: Nat
  for r: Bool
  {ln_use_per_lane_rope(n, m, False{}, r) == False{} : Bool}

def ln_per_lane_rope_needs_vision(n, m, r):
  match n:
    case 0n: {==}
    case 1n: {==}
    case 1n+1n+np:
      ln_rope_and_false_r(Nat.is_ge(1n+1n+np, m))

# promise: models without a decoder rope_c table never enable private per-lane decoder RoPE tables.
# catches: ln_use_per_lane_rope ignores has_rope and tries to allocate zero-sized RoPE tables
law ln_per_lane_rope_needs_rope:
  for +n: Nat
  for +m: Nat
  for v: Bool
  {ln_use_per_lane_rope(n, m, v, False{}) == False{} : Bool}

def ln_per_lane_rope_needs_rope(n, m, v):
  match n v:
    case 0n _: {==}
    case 1n _: {==}
    case 1n+1n+np False{}:
      ln_rope_and_false_r(Nat.is_ge(1n+1n+np, m))
    case 1n+1n+np True{}:
      ln_rope_and_false_r(Nat.is_ge(1n+1n+np, m))

# promise: loads narrower than the configured private-RoPE threshold never enable per-lane decoder RoPE tables.
# catches: ln_use_per_lane_rope ignores min_lanes and allocates private RoPE below the configured threshold
law ln_per_lane_rope_below_min_off:
  for +n: Nat
  for +m: Nat
  for v: Bool
  for r: Bool
  {Bool.or(Nat.is_ge(n, m), Bool.not(ln_use_per_lane_rope(n, m, v, r))) == True{} : Bool}

def ln_rope_or_true_r(b: Bool) -> {Bool.or(b, True{}) == True{} : Bool}:
  match b:
    case True{}: {==}
    case False{}: {==}

def ln_per_lane_rope_below_min_off(n, m, v, r):
  match n:
    case 0n:
      ln_rope_or_true_r(Nat.is_ge(0n, m))
    case 1n:
      ln_rope_or_true_r(Nat.is_ge(1n, m))
    case 1n+1n+np:
      ln_per_lane_rope_below_min_go(Nat.is_ge(1n+1n+np, m), v, r)

# promise: a two-lane vision load with a decoder rope_c table at threshold 2 enables private per-lane RoPE so concurrent vision decode stays reachable.
# catches: ln_use_per_lane_rope returns False{} unconditionally
law ln_per_lane_rope_on_at_two_lanes:
  {ln_use_per_lane_rope(2n, 2n, True{}, True{}) == True{} : Bool}

def ln_per_lane_rope_on_at_two_lanes():
  {==}

def ln_fit_extra_core_fits_go(
  +bp: Nat,
  +ex: Nat,
  +sh: Nat,
  +u: Nat,
  fits1: Bool,
  efits: {Nat.is_le(Nat.add(sh, 1n+bp), u) == fits1 : Bool}
) -> {Bool.or(Nat.is_eq(ln_fit_extra_go(fits1, Nat.add(1n+bp, ex), Nat.sub(u, Nat.add(sh, 1n+bp))), 0n), Nat.is_le(Nat.add(sh, Nat.add(Nat.mul(ln_fit_extra_go(fits1, Nat.add(1n+bp, ex), Nat.sub(u, Nat.add(sh, 1n+bp))), 1n+bp), Nat.mul(Nat.sub(ln_fit_extra_go(fits1, Nat.add(1n+bp, ex), Nat.sub(u, Nat.add(sh, 1n+bp))), 1n), ex))), u)) == True{} : Bool}:
  match fits1:
    case False{}:
      {==}
    case True{}:
      +b1 = Nat.add(sh, 1n+bp)
      +rem = Nat.sub(u, b1)
      +sp = Nat.add(bp, ex)
      +st = {1n+sp : Nat}
      +q = Nat.div(rem, st)
      +hle1 = efits
      +hrem = L.nat_sub_add_cancel(u, b1, hle1)
      +hq = ln_div_mul_le(rem, sp)
      +hle_step = L.nat_add_le_mono(b1, b1, Nat.mul(q, st), rem, L.nat_le_refl(b1), hq)
      +hle_comm = L.nat_le_subst_r(Nat.add(b1, Nat.mul(q, st)), Nat.add(b1, rem), Nat.add(rem, b1), L.nat_add_comm(b1, rem), hle_step)
      +hle_u = L.nat_le_subst_r(Nat.add(b1, Nat.mul(q, st)), Nat.add(rem, b1), u, hrem, hle_comm)
      %Equal.sym(Nat, Nat.sub(q, 0n), q, L.nat_sub_zero_r(q)) : {Nat.is_le(Nat.add(sh, Nat.add(Nat.add(1n+bp, Nat.mul(q, 1n+bp)), Nat.mul(_, ex))), u) == True{} : Bool}
      %Equal.sym(Nat, Nat.add(Nat.add(1n+bp, Nat.mul(q, 1n+bp)), Nat.mul(q, ex)), Nat.add(1n+bp, Nat.add(Nat.mul(q, 1n+bp), Nat.mul(q, ex))), L.nat_add_assoc(1n+bp, Nat.mul(q, 1n+bp), Nat.mul(q, ex))) : {Nat.is_le(Nat.add(sh, _), u) == True{} : Bool}
      %L.nat_mul_add_dist_l(q, 1n+bp, ex) : {Nat.is_le(Nat.add(sh, Nat.add(1n+bp, _)), u) == True{} : Bool}
      %L.nat_add_assoc(sh, 1n+bp, Nat.mul(q, st)) : {Nat.is_le(_, u) == True{} : Bool}
      hle_u

def ln_fit_extra_core_fits_dec(+bp: Nat, +ex: Nat, +sh: Nat, +u: Nat) -> {Bool.or(Nat.is_eq(ln_fit_extra_core(1n+bp, ex, sh, u), 0n), Nat.is_le(Nat.add(sh, Nat.add(Nat.mul(ln_fit_extra_core(1n+bp, ex, sh, u), 1n+bp), Nat.mul(Nat.sub(ln_fit_extra_core(1n+bp, ex, sh, u), 1n), ex))), u)) == True{} : Bool}:
  ln_fit_extra_core_fits_go(bp, ex, sh, u, Nat.is_le(Nat.add(sh, 1n+bp), u), {==})

def ln_fit_extra_core_max_go(
  +bp: Nat,
  +ex: Nat,
  +sh: Nat,
  +u: Nat,
  fits1: Bool,
  efits: {Nat.is_le(Nat.add(sh, 1n+bp), u) == fits1 : Bool}
) -> {Nat.is_lt(u, Nat.add(sh, Nat.add(Nat.mul(1n+ln_fit_extra_go(fits1, Nat.add(1n+bp, ex), Nat.sub(u, Nat.add(sh, 1n+bp))), 1n+bp), Nat.mul(ln_fit_extra_go(fits1, Nat.add(1n+bp, ex), Nat.sub(u, Nat.add(sh, 1n+bp))), ex)))) == True{} : Bool}:
  match fits1:
    case False{}:
      %Equal.sym(Nat, Nat.add(1n+bp, 0n), 1n+bp, L.nat_add_zero_r(1n+bp)) : {Nat.is_lt(u, Nat.add(sh, Nat.add(_, 0n))) == True{} : Bool}
      %Equal.sym(Nat, Nat.add(1n+bp, 0n), 1n+bp, L.nat_add_zero_r(1n+bp)) : {Nat.is_lt(u, Nat.add(sh, _)) == True{} : Bool}
      G.g_nat_not_le_imp_lt(Nat.add(sh, 1n+bp), u, efits)
    case True{}:
      +b1 = Nat.add(sh, 1n+bp)
      +rem = Nat.sub(u, b1)
      +sp = Nat.add(bp, ex)
      +st = {1n+sp : Nat}
      +q = Nat.div(rem, st)
      +hle1 = efits
      +hrem = L.nat_sub_add_cancel(u, b1, hle1)
      +hlt_q = L.nat_add_lt_l(Nat.mul(q, st), Nat.mod(rem, st), st, L.nat_mod_lt(rem, sp))
      +hlt_q2 = L.nat_lt_subst_r(Nat.add(Nat.mul(q, st), Nat.mod(rem, st)), Nat.add(Nat.mul(q, st), st), Nat.add(st, Nat.mul(q, st)), L.nat_add_comm(Nat.mul(q, st), st), hlt_q)
      +hlt_rem = L.nat_lt_subst_l(Nat.add(Nat.mul(q, st), Nat.mod(rem, st)), rem, Nat.add(st, Nat.mul(q, st)), L.nat_div_mod_r(rem, sp), hlt_q2)
      +hlt_b = L.nat_add_lt_l(b1, rem, Nat.add(st, Nat.mul(q, st)), hlt_rem)
      +hlt_b2 = L.nat_lt_subst_l(Nat.add(b1, rem), Nat.add(rem, b1), Nat.add(b1, Nat.add(st, Nat.mul(q, st))), L.nat_add_comm(b1, rem), hlt_b)
      +hlt_u = L.nat_lt_subst_l(Nat.add(rem, b1), u, Nat.add(b1, Nat.add(st, Nat.mul(q, st))), hrem, hlt_b2)
      %Equal.sym(Nat, Nat.add(Nat.add(1n+bp, Nat.mul(1n+q, 1n+bp)), Nat.mul(1n+q, ex)), Nat.add(1n+bp, Nat.add(Nat.mul(1n+q, 1n+bp), Nat.mul(1n+q, ex))), L.nat_add_assoc(1n+bp, Nat.mul(1n+q, 1n+bp), Nat.mul(1n+q, ex))) : {Nat.is_lt(u, Nat.add(sh, _)) == True{} : Bool}
      %L.nat_mul_add_dist_l(1n+q, 1n+bp, ex) : {Nat.is_lt(u, Nat.add(sh, Nat.add(1n+bp, _))) == True{} : Bool}
      %L.nat_add_assoc(sh, 1n+bp, Nat.mul(1n+q, st)) : {Nat.is_lt(u, _) == True{} : Bool}
      hlt_u

def ln_fit_extra_core_max_dec(+bp: Nat, +ex: Nat, +sh: Nat, +u: Nat) -> {Nat.is_lt(u, Nat.add(sh, Nat.add(Nat.mul(1n+ln_fit_extra_core(1n+bp, ex, sh, u), 1n+bp), Nat.mul(ln_fit_extra_core(1n+bp, ex, sh, u), ex)))) == True{} : Bool}:
  ln_fit_extra_core_max_go(bp, ex, sh, u, Nat.is_le(Nat.add(sh, 1n+bp), u), {==})

def ln_use_rope_off(+k: Nat, +m: Nat, +v: Bool, +r: Bool, hoff: {Bool.and(v, r) == False{} : Bool}) -> {ln_use_per_lane_rope(k, m, v, r) == False{} : Bool}:
  %Equal.sym(Bool, Bool.and(v, r), False{}, hoff) : {Bool.and(Nat.is_gt(k, 1n), Bool.and(Nat.is_ge(k, m), _)) == False{} : Bool}
  %Equal.sym(Bool, Bool.and(Nat.is_ge(k, m), False{}), False{}, ln_rope_and_false_r(Nat.is_ge(k, m))) : {Bool.and(Nat.is_gt(k, 1n), _) == False{} : Bool}
  ln_rope_and_false_r(Nat.is_gt(k, 1n))

def ln_ge_iff_le(+a: Nat, +b: Nat) -> {Nat.is_ge(a, b) == Nat.is_le(b, a) : Bool}:
  match a b:
    case 0n 0n: {==}
    case 0n 1n+_: {==}
    case 1n+_ 0n: {==}
    case 1n+ap 1n+bp:
      ln_ge_iff_le(ap, bp)

def ln_ge_imp_le(+a: Nat, +b: Nat, h: {Nat.is_ge(a, b) == True{} : Bool}) -> {Nat.is_le(b, a) == True{} : Bool}:
  %ln_ge_iff_le(a, b) : {_ == True{} : Bool}
  h

def ln_le_imp_ge(+a: Nat, +b: Nat, h: {Nat.is_le(b, a) == True{} : Bool}) -> {Nat.is_ge(a, b) == True{} : Bool}:
  %Equal.sym(Bool, Nat.is_ge(a, b), Nat.is_le(b, a), ln_ge_iff_le(a, b)) : {_ == True{} : Bool}
  h

def ln_ge_false_imp_lt(+a: Nat, +b: Nat, h: {Nat.is_ge(a, b) == False{} : Bool}) -> {Nat.is_lt(a, b) == True{} : Bool}:
  match a b:
    case 0n 0n:
      L.bool_absurd_tf({Nat.is_lt(0n, 0n) == True{} : Bool}, h)
    case 0n 1n+_:
      {==}
    case 1n+ap 0n:
      L.bool_absurd_tf({Nat.is_lt(1n+ap, 0n) == True{} : Bool}, h)
    case 1n+ap 1n+bp:
      ln_ge_false_imp_lt(ap, bp, h)

def ln_le2_imp_gt1(+k: Nat, h: {Nat.is_le(2n, k) == True{} : Bool}) -> {Nat.is_gt(k, 1n) == True{} : Bool}:
  match k:
    case 0n:
      L.bool_absurd({Nat.is_gt(0n, 1n) == True{} : Bool}, h)
    case 1n:
      L.bool_absurd({Nat.is_gt(1n, 1n) == True{} : Bool}, h)
    case 1n+1n+kp:
      {==}

def ln_use_rope_on(+k: Nat, +m: Nat, hge: {Nat.is_ge(k, Nat.max(2n, m)) == True{} : Bool}) -> {ln_use_per_lane_rope(k, m, True{}, True{}) == True{} : Bool}:
  +hle_max = ln_ge_imp_le(k, Nat.max(2n, m), hge)
  +hge2 = L.nat_le_trans(2n, Nat.max(2n, m), k, L.nat_max_ge_l(2n, m), hle_max)
  +hlem = L.nat_le_trans(m, Nat.max(2n, m), k, L.nat_max_ge_r(2n, m), hle_max)
  +hgem = ln_le_imp_ge(k, m, hlem)
  +hgt1 = ln_le2_imp_gt1(k, hge2)
  %Equal.sym(Bool, Nat.is_ge(k, m), True{}, hgem) : {Bool.and(Nat.is_gt(k, 1n), Bool.and(_, True{})) == True{} : Bool}
  %Equal.sym(Bool, Nat.is_gt(k, 1n), True{}, hgt1) : {Bool.and(_, True{}) == True{} : Bool}
  {==}

def ln_use_rope_below_go(
  +kp: Nat,
  +m: Nat,
  b: Bool,
  eb: {Nat.is_ge(1n+1n+kp, m) == b : Bool},
  plt: {Nat.is_lt(1n+1n+kp, Nat.max(2n, m)) == True{} : Bool}
) -> {Bool.and(b, True{}) == False{} : Bool}:
  match b:
    case False{}:
      {==}
    case True{}:
      +hm = ln_ge_imp_le(1n+1n+kp, m, eb)
      +hmax = G.g_nat_max_le(2n, m, 1n+1n+kp, L.nat_le_zero(kp), hm)
      Empty.absurd({Bool.and(True{}, True{}) == False{} : Bool}, L.nat_lt_not_le(1n+1n+kp, Nat.max(2n, m), plt, hmax))

def ln_use_rope_below_thresh(+k: Nat, +m: Nat, plt: {Nat.is_lt(k, Nat.max(2n, m)) == True{} : Bool}) -> {ln_use_per_lane_rope(k, m, True{}, True{}) == False{} : Bool}:
  match k:
    case 0n:
      {==}
    case 1n:
      {==}
    case 1n+1n+kp:
      ln_use_rope_below_go(kp, m, Nat.is_ge(1n+1n+kp, m), {==}, plt)

def ln_sub_zero_of_lt(+u: Nat, +sh: Nat, hlt: {Nat.is_lt(u, sh) == True{} : Bool}) -> {Nat.sub(u, sh) == 0n : Nat}:
  match u sh:
    case 0n 0n:
      {==}
    case 0n 1n+shp:
      {==}
    case 1n+up 0n:
      L.bool_absurd({Nat.sub(1n+up, 0n) == 0n : Nat}, hlt)
    case 1n+up 1n+shp:
      ln_sub_zero_of_lt(up, shp, hlt)

def ln_or_false_l(+x: Bool, +y: Bool, hx: {x == False{} : Bool}, h: {Bool.or(x, y) == True{} : Bool}) -> {y == True{} : Bool}:
  match x:
    case False{}:
      h
    case True{}:
      L.bool_absurd_tf({y == True{} : Bool}, hx)

def ln_fit_plain_go(+bp: Nat, +sh: Nat, +u: Nat, b: Bool, eb: {Nat.is_lt(u, sh) == b : Bool}) -> {Bool.or(Nat.is_eq(ln_lanes_fit(1n+bp, sh, u), 0n), Nat.is_le(Nat.add(sh, Nat.mul(ln_lanes_fit(1n+bp, sh, u), 1n+bp)), u)) == True{} : Bool}:
  match b:
    case True{}:
      +hsub = ln_sub_zero_of_lt(u, sh, eb)
      %Equal.sym(Nat, Nat.sub(u, sh), 0n, hsub) : {Bool.or(Nat.is_eq(Nat.div(_, 1n+bp), 0n), Nat.is_le(Nat.add(sh, Nat.mul(ln_lanes_fit(1n+bp, sh, u), 1n+bp)), u)) == True{} : Bool}
      {==}
    case False{}:
      +hle = ln_or_false_l(Nat.is_lt(u, sh), ln_plan_fits(ln_lanes_fit(1n+bp, sh, u), 1n+bp, sh, u), eb, ln_lanes_fit_fits(bp, sh, u))
      %Equal.sym(Bool, Nat.is_le(Nat.add(sh, Nat.mul(ln_lanes_fit(1n+bp, sh, u), 1n+bp)), u), True{}, hle) : {Bool.or(Nat.is_eq(ln_lanes_fit(1n+bp, sh, u), 0n), _) == True{} : Bool}
      G.g_bool_or_true_r(Nat.is_eq(ln_lanes_fit(1n+bp, sh, u), 0n))

def ln_lanes_fit_plain_fits(+bp: Nat, +sh: Nat, +u: Nat) -> {Bool.or(Nat.is_eq(ln_lanes_fit(1n+bp, sh, u), 0n), Nat.is_le(Nat.add(sh, Nat.mul(ln_lanes_fit(1n+bp, sh, u), 1n+bp)), u)) == True{} : Bool}:
  ln_fit_plain_go(bp, sh, u, Nat.is_lt(u, sh), {==})

def ln_fit_max_go(+bp: Nat, +sh: Nat, +u: Nat, b: Bool, eb: {Nat.is_lt(u, sh) == b : Bool}) -> {Nat.is_lt(u, Nat.add(sh, Nat.mul(1n+ln_lanes_fit(1n+bp, sh, u), 1n+bp))) == True{} : Bool}:
  match b:
    case True{}:
      L.nat_lt_le_trans(u, sh, Nat.add(sh, Nat.mul(1n+ln_lanes_fit(1n+bp, sh, u), 1n+bp)), eb, L.nat_add_le_r(sh, Nat.mul(1n+ln_lanes_fit(1n+bp, sh, u), 1n+bp)))
    case False{}:
      +hle = L.nat_not_lt_imp_le(u, sh, eb)
      +rem = Nat.sub(u, sh)
      +q = Nat.div(rem, 1n+bp)
      +hrem = L.nat_sub_add_cancel(u, sh, hle)
      +hlt_q = L.nat_add_lt_l(Nat.mul(q, 1n+bp), Nat.mod(rem, 1n+bp), 1n+bp, L.nat_mod_lt(rem, bp))
      +hlt_q2 = L.nat_lt_subst_r(Nat.add(Nat.mul(q, 1n+bp), Nat.mod(rem, 1n+bp)), Nat.add(Nat.mul(q, 1n+bp), 1n+bp), Nat.add(1n+bp, Nat.mul(q, 1n+bp)), L.nat_add_comm(Nat.mul(q, 1n+bp), 1n+bp), hlt_q)
      +hlt_rem = L.nat_lt_subst_l(Nat.add(Nat.mul(q, 1n+bp), Nat.mod(rem, 1n+bp)), rem, Nat.add(1n+bp, Nat.mul(q, 1n+bp)), L.nat_div_mod_r(rem, bp), hlt_q2)
      +hlt_s = L.nat_add_lt_l(sh, rem, Nat.mul(1n+q, 1n+bp), hlt_rem)
      +hlt_s2 = L.nat_lt_subst_l(Nat.add(sh, rem), Nat.add(rem, sh), Nat.add(sh, Nat.mul(1n+q, 1n+bp)), L.nat_add_comm(sh, rem), hlt_s)
      L.nat_lt_subst_l(Nat.add(rem, sh), u, Nat.add(sh, Nat.mul(1n+q, 1n+bp)), hrem, hlt_s2)

def ln_lanes_fit_max_core(+bp: Nat, +sh: Nat, +u: Nat) -> {Nat.is_lt(u, Nat.add(sh, Nat.mul(1n+ln_lanes_fit(1n+bp, sh, u), 1n+bp))) == True{} : Bool}:
  ln_fit_max_go(bp, sh, u, Nat.is_lt(u, sh), {==})

def ln_sub1_lt_of_ge2(+t: Nat, ht: {Nat.is_le(2n, t) == True{} : Bool}) -> {Nat.is_lt(Nat.sub(t, 1n), t) == True{} : Bool}:
  match t:
    case 0n:
      L.bool_absurd({Nat.is_lt(0n, 0n) == True{} : Bool}, ht)
    case 1n:
      L.bool_absurd({Nat.is_lt(0n, 1n) == True{} : Bool}, ht)
    case 1n+1n+tp:
      L.nat_lt_succ_self(1n+tp)

def ln_succ_sub1_of_ge2(+t: Nat, ht: {Nat.is_le(2n, t) == True{} : Bool}) -> {1n+Nat.sub(t, 1n) == t : Nat}:
  match t:
    case 0n:
      L.bool_absurd({1n == 0n : Nat}, ht)
    case 1n:
      L.bool_absurd({1n == 1n : Nat}, ht)
    case 1n+1n+tp:
      {==}

def ln_le_subst_l(-x: Nat, -y: Nat, -z: Nat, eq_xy: {x == y : Nat}, h: {Nat.is_le(x, z) == True{} : Bool}) -> {Nat.is_le(y, z) == True{} : Bool}:
  %eq_xy : {Nat.is_le(_, z) == True{} : Bool}
  h

def ln_min_eq_l(+a: Nat, +b: Nat, h: {Nat.is_le(a, b) == True{} : Bool}) -> {Nat.min(a, b) == a : Nat}:
  match a b:
    case 0n _:
      {==}
    case 1n+ap 0n:
      L.bool_absurd({0n == 1n+ap : Nat}, h)
    case 1n+ap 1n+bp:
      %Equal.sym(Nat, Nat.min(ap, bp), ap, ln_min_eq_l(ap, bp, h)) : {1n+_ == 1n+ap : Nat}
      {==}

def ln_min_eq_r(+a: Nat, +b: Nat, h: {Nat.is_le(b, a) == True{} : Bool}) -> {Nat.min(a, b) == b : Nat}:
  match a b:
    case 0n 0n:
      {==}
    case 0n 1n+bp:
      L.bool_absurd({0n == 1n+bp : Nat}, h)
    case 1n+ap 0n:
      {==}
    case 1n+ap 1n+bp:
      %Equal.sym(Nat, Nat.min(ap, bp), bp, ln_min_eq_r(ap, bp, h)) : {1n+_ == 1n+bp : Nat}
      {==}

def ln_fit_extra_below_fits_aux(
  +bp: Nat,
  +sh: Nat,
  +u: Nat,
  +plain: Nat,
  +tm1: Nat,
  hp: {Bool.or(Nat.is_eq(plain, 0n), Nat.is_le(Nat.add(sh, Nat.mul(plain, 1n+bp)), u)) == True{} : Bool},
  bz: Bool,
  ebz: {Nat.is_eq(plain, 0n) == bz : Bool}
) -> {Bool.or(Nat.is_eq(Nat.min(plain, tm1), 0n), Nat.is_le(Nat.add(sh, Nat.mul(Nat.min(plain, tm1), 1n+bp)), u)) == True{} : Bool}:
  match bz:
    case True{}:
      +hp0 = G.g_nat_eq_of_is_eq(plain, 0n, ebz)
      %Equal.sym(Nat, plain, 0n, hp0) : {Bool.or(Nat.is_eq(Nat.min(_, tm1), 0n), Nat.is_le(Nat.add(sh, Nat.mul(Nat.min(plain, tm1), 1n+bp)), u)) == True{} : Bool}
      {==}
    case False{}:
      +hle_u = ln_or_false_l(Nat.is_eq(plain, 0n), Nat.is_le(Nat.add(sh, Nat.mul(plain, 1n+bp)), u), ebz, hp)
      +hmin = L.nat_min_le_l(plain, tm1)
      +hmul = L.nat_mul_le_mono_r(Nat.min(plain, tm1), plain, 1n+bp, hmin)
      +hadd = L.nat_add_le_mono(sh, sh, Nat.mul(Nat.min(plain, tm1), 1n+bp), Nat.mul(plain, 1n+bp), L.nat_le_refl(sh), hmul)
      +hle_below = L.nat_le_trans(Nat.add(sh, Nat.mul(Nat.min(plain, tm1), 1n+bp)), Nat.add(sh, Nat.mul(plain, 1n+bp)), u, hadd, hle_u)
      %Equal.sym(Bool, Nat.is_le(Nat.add(sh, Nat.mul(Nat.min(plain, tm1), 1n+bp)), u), True{}, hle_below) : {Bool.or(Nat.is_eq(Nat.min(plain, tm1), 0n), _) == True{} : Bool}
      G.g_bool_or_true_r(Nat.is_eq(Nat.min(plain, tm1), 0n))

def ln_fit_extra_below_fits(
  +bp: Nat,
  +ex: Nat,
  +sh: Nat,
  +u: Nat,
  +m: Nat,
  ge: Bool,
  ege: {Nat.is_ge(ln_fit_extra_core(1n+bp, ex, sh, u), Nat.max(2n, m)) == ge : Bool}
) -> {Bool.or(Nat.is_eq(Bool.pick(Nat, ge, ln_fit_extra_core(1n+bp, ex, sh, u), Nat.min(ln_lanes_fit(1n+bp, sh, u), Nat.sub(Nat.max(2n, m), 1n))), 0n), Nat.is_le(Nat.add(sh, Nat.add(Nat.mul(Bool.pick(Nat, ge, ln_fit_extra_core(1n+bp, ex, sh, u), Nat.min(ln_lanes_fit(1n+bp, sh, u), Nat.sub(Nat.max(2n, m), 1n))), 1n+bp), Bool.pick(Nat, ln_use_per_lane_rope(Bool.pick(Nat, ge, ln_fit_extra_core(1n+bp, ex, sh, u), Nat.min(ln_lanes_fit(1n+bp, sh, u), Nat.sub(Nat.max(2n, m), 1n))), m, True{}, True{}), Nat.mul(Nat.sub(Bool.pick(Nat, ge, ln_fit_extra_core(1n+bp, ex, sh, u), Nat.min(ln_lanes_fit(1n+bp, sh, u), Nat.sub(Nat.max(2n, m), 1n))), 1n), ex), 0n))), u)) == True{} : Bool}:
  match ge:
    case True{}:
      +extra = ln_fit_extra_core(1n+bp, ex, sh, u)
      +hon = ln_use_rope_on(extra, m, ege)
      %Equal.sym(Bool, ln_use_per_lane_rope(extra, m, True{}, True{}), True{}, hon) : {Bool.or(Nat.is_eq(extra, 0n), Nat.is_le(Nat.add(sh, Nat.add(Nat.mul(extra, 1n+bp), Bool.pick(Nat, _, Nat.mul(Nat.sub(extra, 1n), ex), 0n))), u)) == True{} : Bool}
      ln_fit_extra_core_fits_dec(bp, ex, sh, u)
    case False{}:
      +plain = ln_lanes_fit(1n+bp, sh, u)
      +thresh = {Nat.max(2n, m) : Nat}
      +tm1 = {Nat.sub(thresh, 1n) : Nat}
      +below = {Nat.min(plain, tm1) : Nat}
      +hlt = L.nat_le_lt_trans(below, tm1, thresh, L.nat_min_le_r(plain, tm1), ln_sub1_lt_of_ge2(thresh, L.nat_max_ge_l(2n, m)))
      +hoff = ln_use_rope_below_thresh(below, m, hlt)
      %Equal.sym(Bool, ln_use_per_lane_rope(below, m, True{}, True{}), False{}, hoff) : {Bool.or(Nat.is_eq(below, 0n), Nat.is_le(Nat.add(sh, Nat.add(Nat.mul(below, 1n+bp), Bool.pick(Nat, _, Nat.mul(Nat.sub(below, 1n), ex), 0n))), u)) == True{} : Bool}
      %Equal.sym(Nat, Nat.add(Nat.mul(below, 1n+bp), 0n), Nat.mul(below, 1n+bp), L.nat_add_zero_r(Nat.mul(below, 1n+bp))) : {Bool.or(Nat.is_eq(below, 0n), Nat.is_le(Nat.add(sh, _), u)) == True{} : Bool}
      ln_fit_extra_below_fits_aux(bp, sh, u, plain, tm1, ln_lanes_fit_plain_fits(bp, sh, u), Nat.is_eq(plain, 0n), {==})

# promise: when multi-lane RoPE thresholds apply above min_lanes, every positive lane count reported by ln_lanes_fit_with_extra fits alongside shared bytes and any conditional extra per-lane RoPE bytes within usable HBM.
# catches: ln_lanes_fit_with_extra returns plain ln_lanes_fit without subtracting extra_per_lane when has_vision && has_rope and count >= min_lanes
law ln_lanes_fit_with_extra_fits:
  for +bp: Nat
  for +ex: Nat
  for +sh: Nat
  for +u: Nat
  for +m: Nat
  for v: Bool
  for r: Bool
  {Bool.or(Nat.is_eq(ln_lanes_fit_with_extra(1n+bp, ex, sh, u, m, v, r), 0n), Nat.is_le(Nat.add(sh, Nat.add(Nat.mul(ln_lanes_fit_with_extra(1n+bp, ex, sh, u, m, v, r), 1n+bp), Bool.pick(Nat, ln_use_per_lane_rope(ln_lanes_fit_with_extra(1n+bp, ex, sh, u, m, v, r), m, v, r), Nat.mul(Nat.sub(ln_lanes_fit_with_extra(1n+bp, ex, sh, u, m, v, r), 1n), ex), 0n))), u)) == True{} : Bool}

def ln_lanes_fit_with_extra_fits(bp, ex, sh, u, m, v, r):
  match v r:
    case False{} _:
      +plain = ln_lanes_fit(1n+bp, sh, u)
      %Equal.sym(Bool, ln_use_per_lane_rope(plain, m, False{}, r), False{}, ln_use_rope_off(plain, m, False{}, r, {==})) : {Bool.or(Nat.is_eq(plain, 0n), Nat.is_le(Nat.add(sh, Nat.add(Nat.mul(plain, 1n+bp), Bool.pick(Nat, _, Nat.mul(Nat.sub(plain, 1n), ex), 0n))), u)) == True{} : Bool}
      %Equal.sym(Nat, Nat.add(Nat.mul(plain, 1n+bp), 0n), Nat.mul(plain, 1n+bp), L.nat_add_zero_r(Nat.mul(plain, 1n+bp))) : {Bool.or(Nat.is_eq(plain, 0n), Nat.is_le(Nat.add(sh, _), u)) == True{} : Bool}
      ln_lanes_fit_plain_fits(bp, sh, u)
    case True{} False{}:
      +plain = ln_lanes_fit(1n+bp, sh, u)
      %Equal.sym(Bool, ln_use_per_lane_rope(plain, m, True{}, False{}), False{}, ln_use_rope_off(plain, m, True{}, False{}, {==})) : {Bool.or(Nat.is_eq(plain, 0n), Nat.is_le(Nat.add(sh, Nat.add(Nat.mul(plain, 1n+bp), Bool.pick(Nat, _, Nat.mul(Nat.sub(plain, 1n), ex), 0n))), u)) == True{} : Bool}
      %Equal.sym(Nat, Nat.add(Nat.mul(plain, 1n+bp), 0n), Nat.mul(plain, 1n+bp), L.nat_add_zero_r(Nat.mul(plain, 1n+bp))) : {Bool.or(Nat.is_eq(plain, 0n), Nat.is_le(Nat.add(sh, _), u)) == True{} : Bool}
      ln_lanes_fit_plain_fits(bp, sh, u)
    case True{} True{}:
      ln_fit_extra_below_fits(bp, ex, sh, u, m, Nat.is_ge(ln_fit_extra_core(1n+bp, ex, sh, u), Nat.max(2n, m)), {==})

def ln_fit_max_ge_base(
  +bp: Nat,
  +ex: Nat,
  +sh: Nat,
  +u: Nat,
  +m: Nat,
  +v: Bool,
  +r: Bool,
  +k: Nat,
  hmax: {Nat.is_lt(u, Nat.add(sh, Nat.mul(1n+k, 1n+bp))) == True{} : Bool}
) -> {Nat.is_lt(u, Nat.add(sh, Nat.add(Nat.mul(1n+k, 1n+bp), Bool.pick(Nat, ln_use_per_lane_rope(1n+k, m, v, r), Nat.mul(k, ex), 0n)))) == True{} : Bool}:
  +pk = Bool.pick(Nat, ln_use_per_lane_rope(1n+k, m, v, r), Nat.mul(k, ex), 0n)
  +hle = L.nat_add_le_mono(sh, sh, Nat.mul(1n+k, 1n+bp), Nat.add(Nat.mul(1n+k, 1n+bp), pk), L.nat_le_refl(sh), L.nat_add_le_r(Nat.mul(1n+k, 1n+bp), pk))
  L.nat_lt_le_trans(u, Nat.add(sh, Nat.mul(1n+k, 1n+bp)), Nat.add(sh, Nat.add(Nat.mul(1n+k, 1n+bp), pk)), hmax, hle)

def ln_fit_extra_max_cap_go(
  +bp: Nat,
  +ex: Nat,
  +sh: Nat,
  +u: Nat,
  +m: Nat,
  hge_false: {Nat.is_ge(ln_fit_extra_core(1n+bp, ex, sh, u), Nat.max(2n, m)) == False{} : Bool},
  bpmin: Bool,
  ebpmin: {Nat.is_le(ln_lanes_fit(1n+bp, sh, u), Nat.sub(Nat.max(2n, m), 1n)) == bpmin : Bool}
) -> {Nat.is_lt(u, Nat.add(sh, Nat.add(Nat.mul(1n+Nat.min(ln_lanes_fit(1n+bp, sh, u), Nat.sub(Nat.max(2n, m), 1n)), 1n+bp), Bool.pick(Nat, ln_use_per_lane_rope(1n+Nat.min(ln_lanes_fit(1n+bp, sh, u), Nat.sub(Nat.max(2n, m), 1n)), m, True{}, True{}), Nat.mul(Nat.min(ln_lanes_fit(1n+bp, sh, u), Nat.sub(Nat.max(2n, m), 1n)), ex), 0n)))) == True{} : Bool}:
  match bpmin:
    case True{}:
      +plain = ln_lanes_fit(1n+bp, sh, u)
      +thresh = {Nat.max(2n, m) : Nat}
      +tm1 = {Nat.sub(thresh, 1n) : Nat}
      +hmineq = ln_min_eq_l(plain, tm1, ebpmin)
      %Equal.sym(Nat, Nat.min(plain, tm1), plain, hmineq) : {Nat.is_lt(u, Nat.add(sh, Nat.add(Nat.mul(1n+_, 1n+bp), Bool.pick(Nat, ln_use_per_lane_rope(1n+_, m, True{}, True{}), Nat.mul(_, ex), 0n)))) == True{} : Bool}
      ln_fit_max_ge_base(bp, ex, sh, u, m, True{}, True{}, plain, ln_lanes_fit_max_core(bp, sh, u))
    case False{}:
      +plain = ln_lanes_fit(1n+bp, sh, u)
      +thresh = {Nat.max(2n, m) : Nat}
      +tm1 = {Nat.sub(thresh, 1n) : Nat}
      +extra = ln_fit_extra_core(1n+bp, ex, sh, u)
      +hlt_tp = G.g_nat_not_le_imp_lt(plain, tm1, ebpmin)
      +hmineq = ln_min_eq_r(plain, tm1, L.nat_lt_imp_le(tm1, plain, hlt_tp))
      %Equal.sym(Nat, Nat.min(plain, tm1), tm1, hmineq) : {Nat.is_lt(u, Nat.add(sh, Nat.add(Nat.mul(1n+_, 1n+bp), Bool.pick(Nat, ln_use_per_lane_rope(1n+_, m, True{}, True{}), Nat.mul(_, ex), 0n)))) == True{} : Bool}
      +hgt2 = L.nat_max_ge_l(2n, m)
      +hsucc = ln_succ_sub1_of_ge2(thresh, hgt2)
      +hge1t = ln_le_imp_ge(1n+tm1, thresh, L.nat_le_subst_r(thresh, thresh, 1n+tm1, Equal.sym(Nat, 1n+tm1, thresh, hsucc), L.nat_le_refl(thresh)))
      %Equal.sym(Bool, ln_use_per_lane_rope(1n+tm1, m, True{}, True{}), True{}, ln_use_rope_on(1n+tm1, m, hge1t)) : {Nat.is_lt(u, Nat.add(sh, Nat.add(Nat.mul(1n+tm1, 1n+bp), Bool.pick(Nat, _, Nat.mul(tm1, ex), 0n)))) == True{} : Bool}
      +hlt_et = ln_ge_false_imp_lt(extra, thresh, hge_false)
      +hsle = G.g_nat_lt_imp_succ_le(extra, thresh, hlt_et)
      +h1esucc = ln_le_subst_l(Nat.add(extra, 1n), 1n+extra, thresh, L.nat_add_comm(extra, 1n), hsle)
      +hle1 = L.nat_le_subst_r(1n+extra, thresh, 1n+tm1, Equal.sym(Nat, 1n+tm1, thresh, hsucc), h1esucc)
      +hle_b = hle1
      +hmul1 = L.nat_mul_le_mono_r(1n+extra, 1n+tm1, 1n+bp, hle1)
      +hmul2 = L.nat_mul_le_mono_r(extra, tm1, ex, hle_b)
      +hadd2 = L.nat_add_le_mono(Nat.mul(1n+extra, 1n+bp), Nat.mul(1n+tm1, 1n+bp), Nat.mul(extra, ex), Nat.mul(tm1, ex), hmul1, hmul2)
      +hadd3 = L.nat_add_le_mono(sh, sh, Nat.add(Nat.mul(1n+extra, 1n+bp), Nat.mul(extra, ex)), Nat.add(Nat.mul(1n+tm1, 1n+bp), Nat.mul(tm1, ex)), L.nat_le_refl(sh), hadd2)
      L.nat_lt_le_trans(u, Nat.add(sh, Nat.add(Nat.mul(1n+extra, 1n+bp), Nat.mul(extra, ex))), Nat.add(sh, Nat.add(Nat.mul(1n+tm1, 1n+bp), Nat.mul(tm1, ex))), ln_fit_extra_core_max_dec(bp, ex, sh, u), hadd3)

def ln_fit_extra_below_max(
  +bp: Nat,
  +ex: Nat,
  +sh: Nat,
  +u: Nat,
  +m: Nat,
  ge: Bool,
  ege: {Nat.is_ge(ln_fit_extra_core(1n+bp, ex, sh, u), Nat.max(2n, m)) == ge : Bool}
) -> {Nat.is_lt(u, Nat.add(sh, Nat.add(Nat.mul(1n+Bool.pick(Nat, ge, ln_fit_extra_core(1n+bp, ex, sh, u), Nat.min(ln_lanes_fit(1n+bp, sh, u), Nat.sub(Nat.max(2n, m), 1n))), 1n+bp), Bool.pick(Nat, ln_use_per_lane_rope(1n+Bool.pick(Nat, ge, ln_fit_extra_core(1n+bp, ex, sh, u), Nat.min(ln_lanes_fit(1n+bp, sh, u), Nat.sub(Nat.max(2n, m), 1n))), m, True{}, True{}), Nat.mul(Bool.pick(Nat, ge, ln_fit_extra_core(1n+bp, ex, sh, u), Nat.min(ln_lanes_fit(1n+bp, sh, u), Nat.sub(Nat.max(2n, m), 1n))), ex), 0n)))) == True{} : Bool}:
  match ge:
    case True{}:
      +extra = ln_fit_extra_core(1n+bp, ex, sh, u)
      +hge1 = ln_le_imp_ge(1n+extra, Nat.max(2n, m), L.nat_le_succ_r(Nat.max(2n, m), extra, ln_ge_imp_le(extra, Nat.max(2n, m), ege)))
      %Equal.sym(Bool, ln_use_per_lane_rope(1n+extra, m, True{}, True{}), True{}, ln_use_rope_on(1n+extra, m, hge1)) : {Nat.is_lt(u, Nat.add(sh, Nat.add(Nat.mul(1n+extra, 1n+bp), Bool.pick(Nat, _, Nat.mul(extra, ex), 0n)))) == True{} : Bool}
      ln_fit_extra_core_max_dec(bp, ex, sh, u)
    case False{}:
      ln_fit_extra_max_cap_go(bp, ex, sh, u, m, ege, Nat.is_le(ln_lanes_fit(1n+bp, sh, u), Nat.sub(Nat.max(2n, m), 1n)), {==})

# promise: adding one more lane beyond the count returned by ln_lanes_fit_with_extra always exceeds usable HBM once all conditional per-lane RoPE costs are included.
# catches: ln_lanes_fit_with_extra charges extra_per_lane below min_lanes or when has_vision or has_rope is False{}
law ln_lanes_fit_with_extra_maximal:
  for +bp: Nat
  for +ex: Nat
  for +sh: Nat
  for +u: Nat
  for +m: Nat
  for v: Bool
  for r: Bool
  {Nat.is_lt(u, Nat.add(sh, Nat.add(Nat.mul(1n+ln_lanes_fit_with_extra(1n+bp, ex, sh, u, m, v, r), 1n+bp), Bool.pick(Nat, ln_use_per_lane_rope(1n+ln_lanes_fit_with_extra(1n+bp, ex, sh, u, m, v, r), m, v, r), Nat.mul(ln_lanes_fit_with_extra(1n+bp, ex, sh, u, m, v, r), ex), 0n)))) == True{} : Bool}

def ln_lanes_fit_with_extra_maximal(bp, ex, sh, u, m, v, r):
  match v r:
    case False{} _:
      ln_fit_max_ge_base(bp, ex, sh, u, m, False{}, r, ln_lanes_fit(1n+bp, sh, u), ln_lanes_fit_max_core(bp, sh, u))
    case True{} False{}:
      ln_fit_max_ge_base(bp, ex, sh, u, m, True{}, False{}, ln_lanes_fit(1n+bp, sh, u), ln_lanes_fit_max_core(bp, sh, u))
    case True{} True{}:
      ln_fit_extra_below_max(bp, ex, sh, u, m, Nat.is_ge(ln_fit_extra_core(1n+bp, ex, sh, u), Nat.max(2n, m)), {==})

# ============================================================================
# 18. Host-picked slots, speculative eligibility, and logits columns
# ============================================================================

# Whether a batched K=0 decode slot requires D2H logits readout on the host
# (either because penalties/logit_bias/grammar pick the token on host, or
# because the client requested per-token log-probabilities).
def ln_slot_needs_host_pick(penalised: Bool, want_logprobs: Bool) -> Bool:
  Bool.or(penalised, want_logprobs)

# promise: a slot with penalties, logit_bias, or structured output always reads logits to the host
# harm: host penalties or grammar constraints are silently skipped on a lane slot
# catches: Bool.or replaced by Bool.and in ln_slot_needs_host_pick (drops penalised-only slots)
law ln_penalised_needs_host_pick:
  for want_logprobs: Bool
  {ln_slot_needs_host_pick(True{}, want_logprobs) == True{} : Bool}

def ln_penalised_needs_host_pick(want_logprobs):
  {==}

# promise: a slot requesting log-probabilities always reads logits to the host
# harm: host logprobs are silently skipped after token 0 on logprobs-only lane requests
# catches: ln_slot_needs_host_pick returns penalised directly, ignoring want_logprobs
law ln_logprobs_needs_host_pick:
  for penalised: Bool
  {ln_slot_needs_host_pick(penalised, True{}) == True{} : Bool}

def ln_logprobs_needs_host_pick(penalised):
  match penalised:
    case True{}: {==}
    case False{}: {==}

# Whether a lane slot runs a speculative verify step (`True`) or batched K=0 (`False`).
# A `host_picked` slot (penalties, logit_bias, or grammar) never runs speculative verify.
def ln_slot_uses_spec(
  drafter_loaded: Bool,
  host_picked: Bool,
  spec_sampled_ok: Bool,
  sampled: Bool,
  want_logprobs: Bool,
  spec_logprobs_ok: Bool
) -> Bool:
  Bool.and(
    drafter_loaded,
    Bool.and(
      Bool.not(host_picked),
      Bool.and(
        Bool.or(Bool.not(sampled), spec_sampled_ok),
        Bool.or(Bool.not(want_logprobs), spec_logprobs_ok)
      )
    )
  )

# promise: a host-picked slot (penalties, logit_bias, or grammar) never enters a speculative verify step
# harm: speculative draft acceptance diverges from host penalties/grammar or breaks K=0 token identity
# catches: Bool.not(host_picked) dropped in ln_slot_uses_spec
law ln_host_picked_never_spec:
  for drafter_loaded: Bool
  for spec_sampled_ok: Bool
  for sampled: Bool
  for want_logprobs: Bool
  for spec_logprobs_ok: Bool
  {ln_slot_uses_spec(drafter_loaded, True{}, spec_sampled_ok, sampled, want_logprobs, spec_logprobs_ok) == False{} : Bool}

def ln_host_picked_never_spec(drafter_loaded, spec_sampled_ok, sampled, want_logprobs, spec_logprobs_ok):
  match drafter_loaded:
    case True{}: {==}
    case False{}: {==}

# promise: a slot without a loaded drafter never enters a speculative verify step
# harm: engine attempts speculative execution without compiled drafter state
# catches: drafter_loaded dropped in ln_slot_uses_spec
law ln_no_drafter_never_spec:
  for host_picked: Bool
  for spec_sampled_ok: Bool
  for sampled: Bool
  for want_logprobs: Bool
  for spec_logprobs_ok: Bool
  {ln_slot_uses_spec(False{}, host_picked, spec_sampled_ok, sampled, want_logprobs, spec_logprobs_ok) == False{} : Bool}

def ln_no_drafter_never_spec(host_picked, spec_sampled_ok, sampled, want_logprobs, spec_logprobs_ok):
  {==}

# promise: a sampled slot never enters a speculative verify step when speculative sampling is unavailable
# harm: sampled slot runs greedy speculative verify instead of K=0 sampling
# catches: spec_sampled_ok check omitted when sampled is True{} in ln_slot_uses_spec
law ln_unsampled_spec_blocked:
  for drafter_loaded: Bool
  for host_picked: Bool
  for want_logprobs: Bool
  for spec_logprobs_ok: Bool
  {ln_slot_uses_spec(drafter_loaded, host_picked, False{}, True{}, want_logprobs, spec_logprobs_ok) == False{} : Bool}

def ln_unsampled_spec_blocked(drafter_loaded, host_picked, want_logprobs, spec_logprobs_ok):
  match drafter_loaded:
    case True{}:
      match host_picked:
        case True{}: {==}
        case False{}: {==}
    case False{}:
      {==}

# promise: a slot requesting logprobs never enters a speculative verify step when no speculative logprobs readout exists
# harm: speculative tokens are emitted without requested logprobs or silently drop logprob entries
# catches: spec_logprobs_ok check omitted when want_logprobs is True{} in ln_slot_uses_spec
law ln_logprobs_no_readout_never_spec:
  for drafter_loaded: Bool
  for host_picked: Bool
  for spec_sampled_ok: Bool
  for sampled: Bool
  {ln_slot_uses_spec(drafter_loaded, host_picked, spec_sampled_ok, sampled, True{}, False{}) == False{} : Bool}

def ln_logprobs_no_readout_never_spec(drafter_loaded, host_picked, spec_sampled_ok, sampled):
  match drafter_loaded:
    case False{}:
      {==}
    case True{}:
      match host_picked:
        case True{}:
          {==}
        case False{}:
          match spec_sampled_ok:
            case True{}:
              match sampled:
                case True{}: {==}
                case False{}: {==}
            case False{}:
              match sampled:
                case True{}: {==}
                case False{}: {==}

# promise: an eligible greedy slot with a loaded drafter retains a speculative verify step
# harm: speculation is silently disabled for every slot even when no exclusion applies
# catches: ln_slot_uses_spec returns False{} unconditionally
law ln_eligible_greedy_slot_uses_spec:
  for spec_sampled_ok: Bool
  for spec_logprobs_ok: Bool
  {ln_slot_uses_spec(True{}, False{}, spec_sampled_ok, False{}, False{}, spec_logprobs_ok) == True{} : Bool}

def ln_eligible_greedy_slot_uses_spec(spec_sampled_ok, spec_logprobs_ok):
  {==}

# Whether a request runs its engine's drafter: the engine has one loaded and switched on
# (`drafter_on`), and the request did not ask to run without speculation (`spec_off`, the
# `gaudium_method: "0"` opt-out). An opted-out request decodes on the plain `K = 0` path, the
# exactness reference of every speculative one.
def spec_request_runs_drafter(drafter_on: Bool, spec_off: Bool) -> Bool:
  Bool.and(drafter_on, Bool.not(spec_off))

# promise: a request that opted out of speculation never runs the drafter
# harm: a request that asked for plain decoding is drafted and verified anyway
# catches: Bool.not(spec_off) dropped in spec_request_runs_drafter (the opt-out ignored)
law spec_off_never_runs_drafter:
  for drafter_on: Bool
  {spec_request_runs_drafter(drafter_on, True{}) == False{} : Bool}

def spec_off_never_runs_drafter(drafter_on):
  match drafter_on:
    case True{}: {==}
    case False{}: {==}

# promise: a request that did not opt out runs the drafter exactly when its engine has one switched on
# harm: the opt-out turns speculation off for every request, or a request runs a drafter the engine does not have
# catches: spec_request_runs_drafter returns Bool.not(spec_off) without drafter_on
law spec_kept_follows_engine:
  for drafter_on: Bool
  {spec_request_runs_drafter(drafter_on, False{}) == drafter_on : Bool}

def spec_kept_follows_engine(drafter_on):
  match drafter_on:
    case True{}: {==}
    case False{}: {==}

# Whether a request's opt-out of speculation (`spec_off`) is admitted: with a drafter loaded
# (`drafter_on`), only by an engine that can leave the drafter out of one request while the
# requests beside it keep it (`per_request_ok`); without one, the request runs the plain decode
# anyway. A request that does not opt out is never refused by this rule.
def spec_off_admitted(drafter_on: Bool, per_request_ok: Bool, spec_off: Bool) -> Bool:
  Bool.not(Bool.and(spec_off, Bool.and(drafter_on, Bool.not(per_request_ok))))

# promise: an opt-out of speculation on a model with a drafter is admitted only by an engine that can leave the drafter out of that request
# harm: a request labelled as plain decoding runs speculatively in a batched step that can not leave its drafter out
# catches: Bool.not(per_request_ok) dropped in spec_off_admitted (every opt-out on a model with a drafter refused)
law spec_off_admitted_needs_per_request:
  for per_request_ok: Bool
  {spec_off_admitted(True{}, per_request_ok, True{}) == per_request_ok : Bool}

def spec_off_admitted_needs_per_request(per_request_ok):
  match per_request_ok:
    case True{}: {==}
    case False{}: {==}

# promise: a request that does not opt out of speculation is never refused by the opt-out rule
# harm: ordinary requests are refused with a 400 on an engine that can not leave its drafter out of one request
# catches: spec_off_admitted ignores spec_off (Bool.and(drafter_on, Bool.not(per_request_ok)) refused alone)
law spec_off_admitted_when_kept:
  for drafter_on: Bool
  for per_request_ok: Bool
  {spec_off_admitted(drafter_on, per_request_ok, False{}) == True{} : Bool}

def spec_off_admitted_when_kept(drafter_on, per_request_ok):
  {==}

# promise: an opt-out of speculation on a model without a drafter is never refused (it runs the plain decode anyway)
# harm: a plain-decode request on a model without a drafter is refused with a 400
# catches: drafter_on dropped in spec_off_admitted (every opt-out refused on an engine without per-request opt-out)
law spec_off_admitted_without_drafter:
  for per_request_ok: Bool
  {spec_off_admitted(False{}, per_request_ok, True{}) == True{} : Bool}

def spec_off_admitted_without_drafter(per_request_ok):
  {==}

# Whether a lane slot runs a speculative verify step, for a request that may have opted out of
# speculation (`spec_off`): `ln_slot_uses_spec` with the drafter counted only when the request
# runs it (`spec_request_runs_drafter`).
def ln_slot_uses_spec_req(
  spec_off: Bool,
  drafter_loaded: Bool,
  host_picked: Bool,
  spec_sampled_ok: Bool,
  sampled: Bool,
  want_logprobs: Bool,
  spec_logprobs_ok: Bool
) -> Bool:
  ln_slot_uses_spec(
    spec_request_runs_drafter(drafter_loaded, spec_off),
    host_picked,
    spec_sampled_ok,
    sampled,
    want_logprobs,
    spec_logprobs_ok
  )

# promise: a lane slot whose request opted out of speculation never enters a speculative verify step
# harm: a request that asked for plain decoding is batched into speculative verify steps
# catches: ln_slot_uses_spec_req passes drafter_loaded to ln_slot_uses_spec without the request's opt-out
law ln_spec_off_slot_never_spec:
  for drafter_loaded: Bool
  for host_picked: Bool
  for spec_sampled_ok: Bool
  for sampled: Bool
  for want_logprobs: Bool
  for spec_logprobs_ok: Bool
  {ln_slot_uses_spec_req(True{}, drafter_loaded, host_picked, spec_sampled_ok, sampled, want_logprobs, spec_logprobs_ok) == False{} : Bool}

def ln_spec_off_slot_never_spec(drafter_loaded, host_picked, spec_sampled_ok, sampled, want_logprobs, spec_logprobs_ok):
  match drafter_loaded:
    case True{}: {==}
    case False{}: {==}

# promise: a lane slot whose request did not opt out takes exactly the per-slot rule ln_slot_uses_spec, with every exclusion that rule seals
# harm: the opt-out disables speculation for every request, or bypasses the host-pick, sampling or logprob exclusions
# catches: ln_slot_uses_spec_req passes spec_request_runs_drafter(drafter_loaded, Bool.not(spec_off)) (the opt-out inverted)
law ln_spec_kept_slot_follows_rule:
  for drafter_loaded: Bool
  for host_picked: Bool
  for spec_sampled_ok: Bool
  for sampled: Bool
  for want_logprobs: Bool
  for spec_logprobs_ok: Bool
  {ln_slot_uses_spec_req(False{}, drafter_loaded, host_picked, spec_sampled_ok, sampled, want_logprobs, spec_logprobs_ok) == ln_slot_uses_spec(drafter_loaded, host_picked, spec_sampled_ok, sampled, want_logprobs, spec_logprobs_ok) : Bool}

def ln_spec_kept_slot_follows_rule(drafter_loaded, host_picked, spec_sampled_ok, sampled, want_logprobs, spec_logprobs_ok):
  match drafter_loaded:
    case True{}: {==}
    case False{}: {==}

# Shared activation buffer or workspace size covering two competing buffer or recipe sizes.
def ln_shared_buf_bytes(+a: Nat, +b: Nat) -> Nat:
  Nat.max(a, b)

# promise: a shared lane buffer or workspace is at least as large as the first competing requirement
# harm: under-sizing a shared activation or workspace buffer causes Synapse bind failures or buffer overruns
# catches: ln_shared_buf_bytes returns b alone instead of Nat.max(a, b)
law ln_shared_buf_covers_primary:
  for +a: Nat
  for +b: Nat
  {Nat.is_le(a, ln_shared_buf_bytes(a, b)) == True{} : Bool}

def ln_shared_buf_covers_primary(a, b):
  L.nat_max_ge_l(a, b)

# promise: a shared lane buffer or workspace is at least as large as the second competing requirement
# harm: under-sizing a shared activation or workspace buffer for the K=0 family fails bind or corrupts logits
# catches: ln_shared_buf_bytes returns a alone instead of Nat.max(a, b)
law ln_shared_buf_covers_secondary:
  for +a: Nat
  for +b: Nat
  {Nat.is_le(b, ln_shared_buf_bytes(a, b)) == True{} : Bool}

def ln_shared_buf_covers_secondary(a, b):
  L.nat_max_ge_r(a, b)

# Byte width of one BF16 column in persistent `logits` `{vocab, batch}`.
# rusty-bends: total
def ln_logits_col_bytes(vocab: Nat) -> Nat:
  Nat.mul(vocab, 2n)

# promise: one column's byte count covers its BF16 vocabulary span (`vocab * 2` bytes)
# harm: D2H logits readout truncates the BF16 vocabulary row
# catches: byte factor 2 dropped in ln_logits_col_bytes (returns vocab)
law ln_logits_col_bytes_covers_bf16:
  for +vocab: Nat
  {Nat.is_le(Nat.mul(vocab, 2n), ln_logits_col_bytes(vocab)) == True{} : Bool}

def ln_logits_col_bytes_covers_bf16(vocab):
  L.nat_le_refl(Nat.mul(vocab, 2n))

# Byte offset of batch column `slot` inside persistent BF16 `logits` `{vocab, batch}`.
# rusty-bends: total
def ln_logits_col_offset(slot: Nat, vocab: Nat) -> Nat:
  Nat.mul(slot, ln_logits_col_bytes(vocab))

# Whether column `slot` lies within a `batch`-column persistent BF16 logits buffer of non-empty `vocab`.
def ln_logits_col_fits(slot: Nat, batch: Nat, vocab: Nat) -> Bool:
  Bool.and(Nat.is_lt(slot, batch), Nat.is_gt(vocab, 0n))

def ln_col_lt_imp_succ_le(+a: Nat, +b: Nat, h: {Nat.is_lt(a, b) == True{} : Bool}) -> {Nat.is_le(1n+a, b) == True{} : Bool}:
  match a b:
    case 0n 0n:
      L.bool_absurd({Nat.is_le(1n, 0n) == True{} : Bool}, h)
    case 0n 1n+bp:
      L.nat_le_zero(bp)
    case 1n+ap 0n:
      L.bool_absurd({Nat.is_le(1n+1n+ap, 0n) == True{} : Bool}, h)
    case 1n+ap 1n+bp:
      ln_col_lt_imp_succ_le(ap, bp, h)

def ln_col_fits_at_batch_go(
  +slot: Nat,
  +batch: Nat,
  +vocab: Nat,
  le_b: Bool,
  +e: {le_b == Nat.is_le(batch, slot) : Bool}
) -> {Bool.and(Nat.is_le(batch, slot), ln_logits_col_fits(slot, batch, vocab)) == False{} : Bool}:
  match le_b:
    case False{}:
      %e : {Bool.and(_, ln_logits_col_fits(slot, batch, vocab)) == False{} : Bool}
      {==}
    case True{}:
      h_le = Equal.sym(Bool, True{}, Nat.is_le(batch, slot), e)
      h_lt_f = L.nat_le_lt_false(slot, batch, h_le)
      %Equal.sym(Bool, Nat.is_lt(slot, batch), False{}, h_lt_f) : {Bool.and(Nat.is_le(batch, slot), Bool.and(_, Nat.is_gt(vocab, 0n))) == False{} : Bool}
      %e : {Bool.and(_, False{}) == False{} : Bool}
      {==}

# promise: a column index at or past the batch width is refused before computing a logits slice
# harm: out-of-bounds D2H read past the end of the persistent logits buffer
# catches: slot < batch check dropped in ln_logits_col_fits (returns Nat.is_gt(vocab, 0n))
law ln_logits_col_at_batch_refused:
  for +slot: Nat
  for +batch: Nat
  for +vocab: Nat
  {Bool.and(Nat.is_le(batch, slot), ln_logits_col_fits(slot, batch, vocab)) == False{} : Bool}

def ln_logits_col_at_batch_refused(slot, batch, vocab):
  +s2 = {slot : Nat}
  +b2 = {batch : Nat}
  +v2 = {vocab : Nat}
  ln_col_fits_at_batch_go(s2, b2, v2, Nat.is_le(b2, s2), {==})

# promise: a zero-vocab column is refused before reading logits bytes
# harm: host readout runs with a degenerate zero-length logits row
# catches: vocab > 0 check dropped in ln_logits_col_fits (returns Nat.is_lt(slot, batch))
law ln_logits_col_zero_vocab_refused:
  for slot: Nat
  for batch: Nat
  {ln_logits_col_fits(slot, batch, 0n) == False{} : Bool}

def ln_col_zero_vocab_go(b: Bool) -> {Bool.and(b, False{}) == False{} : Bool}:
  match b:
    case True{}: {==}
    case False{}: {==}

def ln_logits_col_zero_vocab_refused(slot, batch):
  ln_col_zero_vocab_go(Nat.is_lt(slot, batch))

def ln_col_below_batch_go(
  b_lt: Bool,
  +slot: Nat,
  +batch: Nat,
  +vocab: Nat,
  +e_lt: {b_lt == Nat.is_lt(slot, batch) : Bool}
) -> {Bool.or(Bool.or(Bool.not(Nat.is_lt(slot, batch)), Nat.is_eq(vocab, 0n)), ln_logits_col_fits(slot, batch, vocab)) == True{} : Bool}:
  match b_lt:
    case False{}:
      %e_lt : {Bool.or(Bool.or(Bool.not(_), Nat.is_eq(vocab, 0n)), Bool.and(_, Nat.is_gt(vocab, 0n))) == True{} : Bool}
      {==}
    case True{}:
      match vocab:
        case 0n:
          %e_lt : {Bool.or(Bool.or(Bool.not(_), True{}), Bool.and(_, False{})) == True{} : Bool}
          {==}
        case 1n+vp:
          %e_lt : {Bool.or(Bool.or(Bool.not(_), False{}), Bool.and(_, True{})) == True{} : Bool}
          {==}

# promise: every column strictly below batch with positive vocab is admitted
# harm: valid lanes fail to locate or read their logits column
# catches: ln_logits_col_fits returns constant False{}
law ln_logits_col_below_batch_ok:
  for +slot: Nat
  for +batch: Nat
  for +vocab: Nat
  {Bool.or(Bool.or(Bool.not(Nat.is_lt(slot, batch)), Nat.is_eq(vocab, 0n)), ln_logits_col_fits(slot, batch, vocab)) == True{} : Bool}

def ln_logits_col_below_batch_ok(slot, batch, vocab):
  +s2 = {slot : Nat}
  +b2 = {batch : Nat}
  +v2 = {vocab : Nat}
  ln_col_below_batch_go(Nat.is_lt(s2, b2), s2, b2, v2, {==})

def ln_col_within_batch_go(
  +slot: Nat,
  +batch: Nat,
  +vocab: Nat,
  b_lt: Bool,
  +e_lt: {b_lt == Nat.is_lt(slot, batch) : Bool},
  b_v: Bool,
  +e_v: {b_v == Nat.is_gt(vocab, 0n) : Bool}
) -> {Bool.or(Bool.not(ln_logits_col_fits(slot, batch, vocab)), Nat.is_le(Nat.add(ln_logits_col_offset(slot, vocab), ln_logits_col_bytes(vocab)), Nat.mul(batch, Nat.mul(vocab, 2n)))) == True{} : Bool}:
  match b_lt:
    case False{}:
      %e_lt : {Bool.or(Bool.not(Bool.and(_, Nat.is_gt(vocab, 0n))), Nat.is_le(Nat.add(ln_logits_col_offset(slot, vocab), ln_logits_col_bytes(vocab)), Nat.mul(batch, Nat.mul(vocab, 2n)))) == True{} : Bool}
      {==}
    case True{}:
      match b_v:
        case False{}:
          %e_lt : {Bool.or(Bool.not(Bool.and(_, Nat.is_gt(vocab, 0n))), Nat.is_le(Nat.add(ln_logits_col_offset(slot, vocab), ln_logits_col_bytes(vocab)), Nat.mul(batch, Nat.mul(vocab, 2n)))) == True{} : Bool}
          %e_v : {Bool.or(Bool.not(Bool.and(True{}, _)), Nat.is_le(Nat.add(ln_logits_col_offset(slot, vocab), ln_logits_col_bytes(vocab)), Nat.mul(batch, Nat.mul(vocab, 2n)))) == True{} : Bool}
          {==}
        case True{}:
          +stride = {Nat.mul(vocab, 2n) : Nat}
          h_lt = Equal.sym(Bool, True{}, Nat.is_lt(slot, batch), e_lt)
          h_le = ln_col_lt_imp_succ_le(slot, batch, h_lt)
          h_mul = L.nat_mul_le_mono_r(1n+slot, batch, stride, h_le)
          %e_lt : {Bool.or(Bool.not(Bool.and(_, Nat.is_gt(vocab, 0n))), Nat.is_le(Nat.add(Nat.mul(slot, stride), stride), Nat.mul(batch, stride))) == True{} : Bool}
          %e_v : {Bool.or(Bool.not(Bool.and(True{}, _)), Nat.is_le(Nat.add(Nat.mul(slot, stride), stride), Nat.mul(batch, stride))) == True{} : Bool}
          %L.nat_add_comm(stride, Nat.mul(slot, stride)) : {Nat.is_le(_, Nat.mul(batch, stride)) == True{} : Bool}
          h_mul

# promise: every fitting column's verified byte span lies inside the batch*vocab*2 logits buffer
# harm: host logits read crosses past the allocated persistent logits buffer
# catches: slot < batch relaxed to slot <= batch in ln_logits_col_fits
law ln_logits_col_within_batch:
  for +slot: Nat
  for +batch: Nat
  for +vocab: Nat
  {Bool.or(Bool.not(ln_logits_col_fits(slot, batch, vocab)), Nat.is_le(Nat.add(ln_logits_col_offset(slot, vocab), ln_logits_col_bytes(vocab)), Nat.mul(batch, Nat.mul(vocab, 2n)))) == True{} : Bool}

def ln_logits_col_within_batch(slot, batch, vocab):
  +s2 = {slot : Nat}
  +b2 = {batch : Nat}
  +v2 = {vocab : Nat}
  ln_col_within_batch_go(s2, b2, v2, Nat.is_lt(s2, b2), {==}, Nat.is_gt(v2, 0n), {==})

def ln_col_disjoint_go(
  +s1: Nat,
  +s2: Nat,
  +vocab: Nat,
  b_lt: Bool,
  +e_lt: {b_lt == Nat.is_lt(s1, s2) : Bool}
) -> {Bool.or(Bool.not(Nat.is_lt(s1, s2)), Nat.is_le(Nat.add(ln_logits_col_offset(s1, vocab), ln_logits_col_bytes(vocab)), ln_logits_col_offset(s2, vocab))) == True{} : Bool}:
  match b_lt:
    case False{}:
      %e_lt : {Bool.or(Bool.not(_), Nat.is_le(Nat.add(ln_logits_col_offset(s1, vocab), ln_logits_col_bytes(vocab)), ln_logits_col_offset(s2, vocab))) == True{} : Bool}
      {==}
    case True{}:
      +stride = {Nat.mul(vocab, 2n) : Nat}
      h_lt = Equal.sym(Bool, True{}, Nat.is_lt(s1, s2), e_lt)
      h_le = ln_col_lt_imp_succ_le(s1, s2, h_lt)
      h_mul = L.nat_mul_le_mono_r(1n+s1, s2, stride, h_le)
      %e_lt : {Bool.or(Bool.not(_), Nat.is_le(Nat.add(Nat.mul(s1, stride), stride), Nat.mul(s2, stride))) == True{} : Bool}
      %L.nat_add_comm(stride, Nat.mul(s1, stride)) : {Nat.is_le(_, Nat.mul(s2, stride)) == True{} : Bool}
      h_mul

# promise: distinct column byte ranges [slot * vocab * 2, +ln_logits_col_bytes(vocab)) never overlap
# harm: host logprobs or penalties for one lane read logits belonging to another lane
# catches: byte factor 2 dropped in ln_logits_col_offset (Nat.mul(slot, vocab))
law ln_logits_col_disjoint:
  for +s1: Nat
  for +s2: Nat
  for +vocab: Nat
  {Bool.or(Bool.not(Nat.is_lt(s1, s2)), Nat.is_le(Nat.add(ln_logits_col_offset(s1, vocab), ln_logits_col_bytes(vocab)), ln_logits_col_offset(s2, vocab))) == True{} : Bool}

def ln_logits_col_disjoint(s1, s2, vocab):
  +a2 = {s1 : Nat}
  +b2 = {s2 : Nat}
  +v2 = {vocab : Nat}
  ln_col_disjoint_go(a2, b2, v2, Nat.is_lt(a2, b2), {==})

# ============================================================================
# 18. K=0 Sampling Routing & Prefill Error Isolation
# ============================================================================

# Whether a K=0 lane uses the on-card sampler rather than joining the greedy K=0 group or
# picking tokens on the host (host-picked slots handle sampling, penalties, and grammar on host).
def ln_k0_on_card_sampled(sampled: Bool, host_picked: Bool) -> Bool:
  Bool.and(sampled, Bool.not(host_picked))

# promise: a sampled slot without host picking uses the on-card sampled K=0 group instead of falling into the greedy group.
# harm: a sampled request decodes greedily in the unsampled K=0 group, breaking sampled token identity.
# catches: ln_k0_on_card_sampled returns False{} unconditionally or returns host_picked
law ln_k0_sampled_uses_on_card_sampler:
  {ln_k0_on_card_sampled(True{}, False{}) == True{} : Bool}

def ln_k0_sampled_uses_on_card_sampler():
  {==}

# promise: a host-picked slot never joins the on-card sampled K=0 group (on-card sampling skips penalties and grammars).
# harm: host penalties or structured output constraints are bypassed by on-card Gumbel sampling or uploader staging.
# catches: ln_k0_on_card_sampled returns sampled directly, ignoring host_picked
law ln_k0_host_picked_never_on_card_sampled:
  for sampled: Bool
  {ln_k0_on_card_sampled(sampled, True{}) == False{} : Bool}

def ln_k0_host_picked_never_on_card_sampled(sampled):
  match sampled:
    case True{}: {==}
    case False{}: {==}

# promise: a greedy slot never joins the on-card sampled K=0 group.
# harm: a greedy request enters the sampled step group instead of greedy argmax.
# catches: ln_k0_on_card_sampled returns Bool.not(host_picked) directly, ignoring sampled
law ln_k0_greedy_never_on_card_sampled:
  for host_picked: Bool
  {ln_k0_on_card_sampled(False{}, host_picked) == False{} : Bool}

def ln_k0_greedy_never_on_card_sampled(host_picked):
  {==}

# Whether a lane can serve a sampled request (`on_card_sampled` compiled in, or `host_picked` on host).
def ln_k0_can_sample(on_card_sampled: Bool, host_picked: Bool) -> Bool:
  Bool.or(on_card_sampled, host_picked)

# promise: a host-picked request can always sample in a lane even when no on-card sampler recipe is compiled.
# harm: penalised or constrained sampled requests are falsely rejected on engines without on-card sampler recipes.
# catches: ln_k0_can_sample returns on_card_sampled directly, ignoring host_picked
law ln_k0_host_pick_can_sample:
  for on_card: Bool
  {ln_k0_can_sample(on_card, True{}) == True{} : Bool}

def ln_k0_host_pick_can_sample(on_card):
  match on_card:
    case True{}: {==}
    case False{}: {==}

# promise: an engine lacking an on-card sampler cannot serve a non-host-picked sampled request.
# harm: a sampled request passes admission on an unsampled engine and decodes greedily instead of failing admission.
# catches: ln_k0_can_sample returns True{} unconditionally
law ln_k0_no_sampler_no_host_pick_cannot_sample:
  {ln_k0_can_sample(False{}, False{}) == False{} : Bool}

def ln_k0_no_sampler_no_host_pick_cannot_sample():
  {==}

# promise: an engine with an on-card sampler can serve a plain sampled request without host picking.
# harm: plain sampled requests are falsely refused even when on-card sampling is loaded.
# catches: ln_k0_can_sample returns host_picked directly, ignoring on_card_sampled
law ln_k0_on_card_sampler_can_sample:
  {ln_k0_can_sample(True{}, False{}) == True{} : Bool}

def ln_k0_on_card_sampler_can_sample():
  {==}

# Kind of error raised by one lane's prefill (`LnErrRequestLocal` for host-pick / grammar /
# logit_bias rejections before any device drain error; `LnErrDevice` for HPU/DMA/recipe faults).
type LnPrefillErr is Data:
  LnErrRequestLocal{}
  LnErrDevice{}

# Whether a prefill failure on one lane ends the whole lane session (`True`) or isolates to
# failing and releasing only the offending lane (`False`). Only a request-local failure after
# confirmed stream drain stays isolated; any device failure or failed drain ends the session.
def ln_prefill_err_ends_session(kind: LnPrefillErr, drain_ok: Bool) -> Bool:
  match kind drain_ok:
    case LnErrRequestLocal{} True{}:
      False{}
    case _ _:
      True{}

# promise: a request-local prefill error after a clean stream drain does not fail other active lanes.
# harm: one malformed request (for example conflicting logit_bias and grammar) aborts every other active lane.
# catches: ln_prefill_err_ends_session returns True{} unconditionally
law ln_request_local_prefill_err_isolated:
  {ln_prefill_err_ends_session(LnErrRequestLocal{}, True{}) == False{} : Bool}

def ln_request_local_prefill_err_isolated():
  {==}

# promise: a device or stream prefill error always ends the lane session even when a drain check passes.
# harm: a broken device state is treated as request-local and leaves subsequent lanes running on corrupt device state.
# catches: ln_prefill_err_ends_session returns False{} whenever drain_ok is True{}, ignoring LnErrDevice{}
law ln_device_prefill_err_ends_session:
  for drain_ok: Bool
  {ln_prefill_err_ends_session(LnErrDevice{}, drain_ok) == True{} : Bool}

def ln_device_prefill_err_ends_session(drain_ok):
  match drain_ok:
    case True{}: {==}
    case False{}: {==}

# promise: an unconfirmed stream drain after any prefill error always ends the lane session so the poisoned device is disposed.
# harm: lanes continue admitting or stepping on an undrained device and empty staging buffers after a request-local error.
# catches: ln_prefill_err_ends_session ignores drain_ok and returns False{} for LnErrRequestLocal{} even when drain_ok is False{}
law ln_undrained_prefill_err_ends_session:
  for kind: LnPrefillErr
  {ln_prefill_err_ends_session(kind, False{}) == True{} : Bool}

def ln_undrained_prefill_err_ends_session(kind):
  match kind:
    case LnErrRequestLocal{}: {==}
    case LnErrDevice{}: {==}
