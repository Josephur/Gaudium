import Base
import nat_lemmas.bend as L
import lemmas.bend as G

# Card sharing (`--card-queue`, docs/card-sharing.md): the decisions of the server as a member of
# the card queue, the cooperative lock that several programs take before they open the one card.
#
# Decisions kept here:
#   - the membership state machine (`cs_step`): the server opens the device only after the queue
#     granted it the card, gives the lock back only after a release whose device check passed,
#     leaves the queue when no request needs the card any more, and gives back a grant that came
#     after it stopped waiting;
#   - a model switch keeps the lock: the old engine is dropped, the device check passes, the new
#     one is opened (`CsEvReopen`);
#   - whether the server wants a ticket at all (`cs_wants_ticket`: a request waits, and the server
#     is neither parked nor stopping), and when a grant nobody uses any more is given back
#     (`cs_abandons_open`);
#   - what each transition asks of the shell (`cs_may_open`, `cs_joins_queue`,
#     `cs_leaves_queue`, `cs_unlocks`);
#   - the idle rules (`cs_idle_action`): never release while a request runs or a model loads;
#     release to a waiting job after the yield time (shorter once that job has waited the
#     fairness time); without a waiter only after the long release time (0: never); always on an
#     explicit park; never on an idle rule while `hold` is set.

# ============================================================================
# 1. Types
# ============================================================================

# Where the server stands with the queue and the device.
#   CsOff       no ticket, no lock, no device
#   CsQueued    a ticket in the queue; waiting for the grant
#   CsOpening   granted; the engine is loading (the device is opened here)
#   CsHeld      the engine is on the card
#   CsYielding  the engine is being dropped; the lock is kept until the device check passes
#   CsStuck     the engine was dropped but the device still shows a compute context: the lock is
#               kept, nothing is opened, the check is repeated
type CsState is Data:
  CsOff{}
  CsQueued{}
  CsOpening{}
  CsHeld{}
  CsYielding{}
  CsStuck{}

type CsEvent is Data:
  # a request (or a start) needs the card
  CsEvWant{}
  # the queue granted the card
  CsEvGranted{}
  # the queue refused the ticket (the card is STUCK, or the queue tool failed)
  CsEvRefused{}
  # no request needs the card any more
  CsEvCancel{}
  # the engine finished loading
  CsEvLoaded{}
  # the engine did not load
  CsEvLoadFailed{}
  # the idle rules said release
  CsEvYield{}
  # the engine is dropped and the device shows no compute context
  CsEvReleased{}
  # the engine is dropped but the device still shows a compute context
  CsEvReleaseStuck{}
  # look at the device again
  CsEvRecheck{}
  # the engine was dropped to load another model and the device check passed (the lock is kept)
  CsEvReopen{}

type CsAction is Data:
  CsKeep{}
  CsRelease{}

# ============================================================================
# 2. Membership state machine
# ============================================================================

def cs_step(s: CsState, ev: CsEvent) -> CsState:
  match s ev:
    case CsOff{} CsEvWant{}:
      CsQueued{}
    case CsOff{} CsEvGranted{}:
      CsYielding{}
    case CsQueued{} CsEvGranted{}:
      CsOpening{}
    case CsQueued{} CsEvCancel{}:
      CsOff{}
    case CsQueued{} CsEvRefused{}:
      CsOff{}
    case CsOpening{} CsEvLoaded{}:
      CsHeld{}
    case CsOpening{} CsEvLoadFailed{}:
      CsYielding{}
    case CsHeld{} CsEvYield{}:
      CsYielding{}
    case CsHeld{} CsEvReopen{}:
      CsOpening{}
    case CsYielding{} CsEvReleased{}:
      CsOff{}
    case CsYielding{} CsEvReleaseStuck{}:
      CsStuck{}
    case CsStuck{} CsEvRecheck{}:
      CsYielding{}
    case st _:
      st

# The device may be opened (the engine loaded) only in this state.
def cs_may_open(s: CsState) -> Bool:
  match s:
    case CsOpening{}:
      True{}
    case _:
      False{}

# The server has a ticket in the queue (its waiter runs).
def cs_has_ticket(s: CsState) -> Bool:
  match s:
    case CsQueued{}:
      True{}
    case _:
      False{}

# The server holds the queue's lock.
def cs_holds_lock(s: CsState) -> Bool:
  match s:
    case CsOpening{}:
      True{}
    case CsHeld{}:
      True{}
    case CsYielding{}:
      True{}
    case CsStuck{}:
      True{}
    case _:
      False{}

# The server has the card's turn: the engine may load, or is loaded. Device work (a load, a model
# switch) goes on only with the turn.
def cs_has_turn(s: CsState) -> Bool:
  match s:
    case CsOpening{}:
      True{}
    case CsHeld{}:
      True{}
    case _:
      False{}

def cs_is_yielding(s: CsState) -> Bool:
  match s:
    case CsYielding{}:
      True{}
    case _:
      False{}

def cs_is_held(s: CsState) -> Bool:
  match s:
    case CsHeld{}:
      True{}
    case _:
      False{}

def cs_is_opening(s: CsState) -> Bool:
  match s:
    case CsOpening{}:
      True{}
    case _:
      False{}

def cs_ev_is_grant(ev: CsEvent) -> Bool:
  match ev:
    case CsEvGranted{}:
      True{}
    case _:
      False{}

def cs_ev_is_reopen(ev: CsEvent) -> Bool:
  match ev:
    case CsEvReopen{}:
      True{}
    case _:
      False{}

def cs_ev_is_released(ev: CsEvent) -> Bool:
  match ev:
    case CsEvReleased{}:
      True{}
    case _:
      False{}

# This transition starts the server's waiter (a ticket appears).
def cs_joins_queue(+s: CsState, +ev: CsEvent) -> Bool:
  Bool.and(Bool.not(cs_has_ticket(s)), cs_has_ticket(cs_step(s, ev)))

# This transition stops the server's waiter (its ticket goes).
def cs_leaves_queue(+s: CsState, +ev: CsEvent) -> Bool:
  Bool.and(cs_has_ticket(s), Bool.not(cs_has_ticket(cs_step(s, ev))))

# This transition gives the queue's lock back.
def cs_unlocks(+s: CsState, +ev: CsEvent) -> Bool:
  Bool.and(cs_holds_lock(s), Bool.not(cs_holds_lock(cs_step(s, ev))))

# This transition is the one where the device gets opened.
def cs_starts_open(+s: CsState, +ev: CsEvent) -> Bool:
  Bool.and(Bool.not(cs_may_open(s)), cs_may_open(cs_step(s, ev)))

# The server wants a ticket in the queue: a request waits for the card, and the server is not
# parked, not stopping and not in the pause after a refusal (`blocked`: the requests that met the
# refusal have not all failed yet). A server that queues and no longer wants a ticket leaves.
def cs_wants_ticket(+wanted: Nat, blocked: Bool, parked: Bool, stopping: Bool) -> Bool:
  Bool.and(Nat.is_gt(wanted, 0n), Bool.not(Bool.or(blocked, Bool.or(parked, stopping))))

# A grant that nobody uses is given back: no load runs, no request waits, and `grace_s` passed
# since the grant.
def cs_abandons_open(loading: Bool, +wanted: Nat, +since_s: Nat, +grace_s: Nat) -> Bool:
  Bool.and(Bool.not(Bool.or(loading, Nat.is_gt(wanted, 0n))), Nat.is_le(grace_s, since_s))

# ============================================================================
# 3. Idle rules
# ============================================================================

def cs_is_release(a: CsAction) -> Bool:
  match a:
    case CsRelease{}:
      True{}
    case CsKeep{}:
      False{}

def cs_bool_action(r: Bool) -> CsAction:
  match r:
    case True{}:
      CsRelease{}
    case False{}:
      CsKeep{}

# Release with nobody waiting: after `release_s` idle seconds; 0 keeps the card.
def cs_release_due(+idle_s: Nat, +release_s: Nat) -> Bool:
  Bool.and(Nat.is_gt(release_s, 0n), Nat.is_le(release_s, idle_s))

# The oldest waiting job has waited the fairness time (`fair_s`; 0: off).
def cs_fair_due(+waited_s: Nat, +fair_s: Nat) -> Bool:
  Bool.and(Nat.is_gt(fair_s, 0n), Nat.is_le(fair_s, waited_s))

def cs_yield_after_on(fair: Bool, +yield_s: Nat, +pause_s: Nat) -> Nat:
  match fair:
    case True{}:
      Nat.min(yield_s, pause_s)
    case False{}:
      yield_s

# Idle seconds after which the server yields to a waiting job: `yield_s`, or the shorter pause
# `pause_s` once the oldest waiter has waited `fair_s`.
def cs_yield_after(+yield_s: Nat, +pause_s: Nat, +waited_s: Nat, +fair_s: Nat) -> Nat:
  cs_yield_after_on(cs_fair_due(waited_s, fair_s), yield_s, pause_s)

def cs_free_action(park: Bool, hold: Bool, waited: Bool, yield_due: Bool, release_due: Bool) -> CsAction:
  match park:
    case True{}:
      CsRelease{}
    case False{}:
      match hold:
        case True{}:
          CsKeep{}
        case False{}:
          cs_bool_action(Bool.or(Bool.and(waited, yield_due), release_due))

def cs_held_action(busy: Bool, hold: Bool, park: Bool, waited: Bool, yield_due: Bool, release_due: Bool) -> CsAction:
  match busy:
    case True{}:
      CsKeep{}
    case False{}:
      cs_free_action(park, hold, waited, yield_due, release_due)

# What the idle watchdog does now. `active`: requests running; `hold`: the hold switch;
# `park`: an explicit park is asked for; `waiters`: other tickets in the queue; `idle_s`:
# seconds since the last request ended; `waited_s`: how long the oldest waiter has waited;
# `yield_s`, `pause_s`, `fair_s`, `release_s`: the limits (`--idle-yield`,
# `--card-fair-pause`, `--card-fair-wait`, `--idle-release`).
def cs_idle_action(st: CsState, +active: Nat, hold: Bool, park: Bool, +waiters: Nat, +idle_s: Nat, +waited_s: Nat, +yield_s: Nat, +pause_s: Nat, +fair_s: Nat, +release_s: Nat) -> CsAction:
  match st:
    case CsHeld{}:
      cs_held_action(Nat.is_gt(active, 0n), hold, park, Nat.is_gt(waiters, 0n), Nat.is_le(cs_yield_after(yield_s, pause_s, waited_s, fair_s), idle_s), cs_release_due(idle_s, release_s))
    case CsOff{}:
      CsKeep{}
    case CsQueued{}:
      CsKeep{}
    case CsOpening{}:
      CsKeep{}
    case CsYielding{}:
      CsKeep{}
    case CsStuck{}:
      CsKeep{}

# ============================================================================
# 4. Helper lemmas (erased before Rust codegen)
# ============================================================================

def cs_after_le.aux(+yield_s: Nat, +pause_s: Nat, b: Bool) -> {Nat.is_le(cs_yield_after_on(b, yield_s, pause_s), yield_s) == True{} : Bool}:
  match b:
    case True{}:
      L.nat_min_le_l(yield_s, pause_s)
    case False{}:
      L.nat_le_refl(yield_s)

# The fairness rule only ever shortens the wait: the yield time is at most `yield_s`.
def cs_after_le(+yield_s: Nat, +pause_s: Nat, +waited_s: Nat, +fair_s: Nat) -> {Nat.is_le(cs_yield_after(yield_s, pause_s, waited_s, fair_s), yield_s) == True{} : Bool}:
  cs_after_le.aux(yield_s, pause_s, cs_fair_due(waited_s, fair_s))

# ============================================================================
# 5. Laws: the state machine
# ============================================================================

# promise: the device is opened only on the queue's grant to a waiting server, or to load another model while the server keeps the lock it was granted.
# harm: a server that opens the device without a grant can start beside another job and crash both.
# catches: CsOff + CsEvWant goes straight to CsOpening (re-acquire without queueing)
law cs_open_only_from_grant:
  for +s: CsState
  for +ev: CsEvent
  {Bool.and(cs_starts_open(s, ev), Bool.not(Bool.or(Bool.and(cs_has_ticket(s), cs_ev_is_grant(ev)), Bool.and(cs_is_held(s), cs_ev_is_reopen(ev))))) == False{} : Bool}

def cs_open_only_from_grant(s, ev):
  match s ev:
    case CsOff{} CsEvWant{}: {==}
    case CsOff{} CsEvGranted{}: {==}
    case CsOff{} CsEvRefused{}: {==}
    case CsOff{} CsEvCancel{}: {==}
    case CsOff{} CsEvLoaded{}: {==}
    case CsOff{} CsEvLoadFailed{}: {==}
    case CsOff{} CsEvYield{}: {==}
    case CsOff{} CsEvReleased{}: {==}
    case CsOff{} CsEvReleaseStuck{}: {==}
    case CsOff{} CsEvRecheck{}: {==}
    case CsOff{} CsEvReopen{}: {==}
    case CsQueued{} CsEvWant{}: {==}
    case CsQueued{} CsEvGranted{}: {==}
    case CsQueued{} CsEvRefused{}: {==}
    case CsQueued{} CsEvCancel{}: {==}
    case CsQueued{} CsEvLoaded{}: {==}
    case CsQueued{} CsEvLoadFailed{}: {==}
    case CsQueued{} CsEvYield{}: {==}
    case CsQueued{} CsEvReleased{}: {==}
    case CsQueued{} CsEvReleaseStuck{}: {==}
    case CsQueued{} CsEvRecheck{}: {==}
    case CsQueued{} CsEvReopen{}: {==}
    case CsOpening{} CsEvWant{}: {==}
    case CsOpening{} CsEvGranted{}: {==}
    case CsOpening{} CsEvRefused{}: {==}
    case CsOpening{} CsEvCancel{}: {==}
    case CsOpening{} CsEvLoaded{}: {==}
    case CsOpening{} CsEvLoadFailed{}: {==}
    case CsOpening{} CsEvYield{}: {==}
    case CsOpening{} CsEvReleased{}: {==}
    case CsOpening{} CsEvReleaseStuck{}: {==}
    case CsOpening{} CsEvRecheck{}: {==}
    case CsOpening{} CsEvReopen{}: {==}
    case CsHeld{} CsEvWant{}: {==}
    case CsHeld{} CsEvGranted{}: {==}
    case CsHeld{} CsEvRefused{}: {==}
    case CsHeld{} CsEvCancel{}: {==}
    case CsHeld{} CsEvLoaded{}: {==}
    case CsHeld{} CsEvLoadFailed{}: {==}
    case CsHeld{} CsEvYield{}: {==}
    case CsHeld{} CsEvReleased{}: {==}
    case CsHeld{} CsEvReleaseStuck{}: {==}
    case CsHeld{} CsEvRecheck{}: {==}
    case CsHeld{} CsEvReopen{}: {==}
    case CsYielding{} CsEvWant{}: {==}
    case CsYielding{} CsEvGranted{}: {==}
    case CsYielding{} CsEvRefused{}: {==}
    case CsYielding{} CsEvCancel{}: {==}
    case CsYielding{} CsEvLoaded{}: {==}
    case CsYielding{} CsEvLoadFailed{}: {==}
    case CsYielding{} CsEvYield{}: {==}
    case CsYielding{} CsEvReleased{}: {==}
    case CsYielding{} CsEvReleaseStuck{}: {==}
    case CsYielding{} CsEvRecheck{}: {==}
    case CsYielding{} CsEvReopen{}: {==}
    case CsStuck{} CsEvWant{}: {==}
    case CsStuck{} CsEvGranted{}: {==}
    case CsStuck{} CsEvRefused{}: {==}
    case CsStuck{} CsEvCancel{}: {==}
    case CsStuck{} CsEvLoaded{}: {==}
    case CsStuck{} CsEvLoadFailed{}: {==}
    case CsStuck{} CsEvYield{}: {==}
    case CsStuck{} CsEvReleased{}: {==}
    case CsStuck{} CsEvReleaseStuck{}: {==}
    case CsStuck{} CsEvRecheck{}: {==}
    case CsStuck{} CsEvReopen{}: {==}

# promise: the queue's lock is given back only when a release finishes with its device check passed.
# harm: giving the lock back while the engine may still hold the device lets the next job open it on top.
# catches: CsHeld + CsEvCancel goes to CsOff (the lock given back with the engine still on the card)
law cs_unlock_only_after_release:
  for +s: CsState
  for +ev: CsEvent
  {Bool.and(cs_unlocks(s, ev), Bool.not(Bool.and(cs_is_yielding(s), cs_ev_is_released(ev)))) == False{} : Bool}

def cs_unlock_only_after_release(s, ev):
  match s ev:
    case CsOff{} CsEvWant{}: {==}
    case CsOff{} CsEvGranted{}: {==}
    case CsOff{} CsEvRefused{}: {==}
    case CsOff{} CsEvCancel{}: {==}
    case CsOff{} CsEvLoaded{}: {==}
    case CsOff{} CsEvLoadFailed{}: {==}
    case CsOff{} CsEvYield{}: {==}
    case CsOff{} CsEvReleased{}: {==}
    case CsOff{} CsEvReleaseStuck{}: {==}
    case CsOff{} CsEvRecheck{}: {==}
    case CsOff{} CsEvReopen{}: {==}
    case CsQueued{} CsEvWant{}: {==}
    case CsQueued{} CsEvGranted{}: {==}
    case CsQueued{} CsEvRefused{}: {==}
    case CsQueued{} CsEvCancel{}: {==}
    case CsQueued{} CsEvLoaded{}: {==}
    case CsQueued{} CsEvLoadFailed{}: {==}
    case CsQueued{} CsEvYield{}: {==}
    case CsQueued{} CsEvReleased{}: {==}
    case CsQueued{} CsEvReleaseStuck{}: {==}
    case CsQueued{} CsEvRecheck{}: {==}
    case CsQueued{} CsEvReopen{}: {==}
    case CsOpening{} CsEvWant{}: {==}
    case CsOpening{} CsEvGranted{}: {==}
    case CsOpening{} CsEvRefused{}: {==}
    case CsOpening{} CsEvCancel{}: {==}
    case CsOpening{} CsEvLoaded{}: {==}
    case CsOpening{} CsEvLoadFailed{}: {==}
    case CsOpening{} CsEvYield{}: {==}
    case CsOpening{} CsEvReleased{}: {==}
    case CsOpening{} CsEvReleaseStuck{}: {==}
    case CsOpening{} CsEvRecheck{}: {==}
    case CsOpening{} CsEvReopen{}: {==}
    case CsHeld{} CsEvWant{}: {==}
    case CsHeld{} CsEvGranted{}: {==}
    case CsHeld{} CsEvRefused{}: {==}
    case CsHeld{} CsEvCancel{}: {==}
    case CsHeld{} CsEvLoaded{}: {==}
    case CsHeld{} CsEvLoadFailed{}: {==}
    case CsHeld{} CsEvYield{}: {==}
    case CsHeld{} CsEvReleased{}: {==}
    case CsHeld{} CsEvReleaseStuck{}: {==}
    case CsHeld{} CsEvRecheck{}: {==}
    case CsHeld{} CsEvReopen{}: {==}
    case CsYielding{} CsEvWant{}: {==}
    case CsYielding{} CsEvGranted{}: {==}
    case CsYielding{} CsEvRefused{}: {==}
    case CsYielding{} CsEvCancel{}: {==}
    case CsYielding{} CsEvLoaded{}: {==}
    case CsYielding{} CsEvLoadFailed{}: {==}
    case CsYielding{} CsEvYield{}: {==}
    case CsYielding{} CsEvReleased{}: {==}
    case CsYielding{} CsEvReleaseStuck{}: {==}
    case CsYielding{} CsEvRecheck{}: {==}
    case CsYielding{} CsEvReopen{}: {==}
    case CsStuck{} CsEvWant{}: {==}
    case CsStuck{} CsEvGranted{}: {==}
    case CsStuck{} CsEvRefused{}: {==}
    case CsStuck{} CsEvCancel{}: {==}
    case CsStuck{} CsEvLoaded{}: {==}
    case CsStuck{} CsEvLoadFailed{}: {==}
    case CsStuck{} CsEvYield{}: {==}
    case CsStuck{} CsEvReleased{}: {==}
    case CsStuck{} CsEvReleaseStuck{}: {==}
    case CsStuck{} CsEvRecheck{}: {==}
    case CsStuck{} CsEvReopen{}: {==}

# promise: the server never waits in the queue for a card it already holds.
# harm: a ticket beside the lock would hand the server a second grant, or block every job behind it.
# catches: CsOpening counted as having a ticket
law cs_ticket_or_lock:
  for +s: CsState
  {Bool.and(cs_has_ticket(s), cs_holds_lock(s)) == False{} : Bool}

def cs_ticket_or_lock(s):
  match s:
    case CsOff{}: {==}
    case CsQueued{}: {==}
    case CsOpening{}: {==}
    case CsHeld{}: {==}
    case CsYielding{}: {==}
    case CsStuck{}: {==}

# promise: when no request needs the card any more, or the queue refuses the ticket, a waiting server leaves the queue.
# harm: a cancelled start that keeps its ticket takes the card later with nobody to serve.
# catches: CsQueued + CsEvCancel stays CsQueued
law cs_cancel_leaves_queue:
  {Bool.and(cs_leaves_queue(CsQueued{}, CsEvCancel{}), cs_leaves_queue(CsQueued{}, CsEvRefused{})) == True{} : Bool}

def cs_cancel_leaves_queue():
  {==}

# promise: a request that finds the server off the card puts it in the queue.
# harm: a request that never queues waits forever, or opens the device without a grant.
# catches: CsOff + CsEvWant stays CsOff
law cs_want_joins_queue:
  {cs_joins_queue(CsOff{}, CsEvWant{}) == True{} : Bool}

def cs_want_joins_queue():
  {==}

# promise: the queue's grant to a waiting server lets it open the device.
# harm: a grant that never opens leaves the card locked and unused.
# catches: CsQueued + CsEvGranted goes to CsYielding
law cs_grant_opens:
  {cs_starts_open(CsQueued{}, CsEvGranted{}) == True{} : Bool}

def cs_grant_opens():
  {==}

# promise: the device may be opened only while the server loads the engine under the queue's lock.
# harm: a server allowed to open the device in any other state opens it beside another job, or twice.
# catches: cs_may_open true in CsHeld (the device opened on top of the loaded engine)
law cs_may_open_only_opening:
  for +s: CsState
  {Bool.and(cs_may_open(s), Bool.not(Bool.and(cs_is_opening(s), cs_holds_lock(s)))) == False{} : Bool}

def cs_may_open_only_opening(s):
  match s:
    case CsOff{}: {==}
    case CsQueued{}: {==}
    case CsOpening{}: {==}
    case CsHeld{}: {==}
    case CsYielding{}: {==}
    case CsStuck{}: {==}

# promise: a server that holds the card can load another model without giving the lock back.
# harm: a model switch that cannot reopen leaves the request without an engine, or the lock held by none.
# catches: CsHeld + CsEvReopen stays CsHeld
law cs_reopen_opens:
  {Bool.and(cs_starts_open(CsHeld{}, CsEvReopen{}), cs_may_open(cs_step(CsHeld{}, CsEvReopen{}))) == True{} : Bool}

def cs_reopen_opens():
  {==}

# promise: the server has the card's turn only while it loads or holds the engine under the queue's lock.
# harm: a request that goes on without the turn opens the device beside another job, or beside a release that has not finished.
# catches: CsYielding counted as having the turn
law cs_turn_only_in_use:
  for +s: CsState
  {Bool.and(cs_has_turn(s), Bool.not(Bool.and(cs_holds_lock(s), Bool.or(cs_is_opening(s), cs_is_held(s))))) == False{} : Bool}

def cs_turn_only_in_use(s):
  match s:
    case CsOff{}: {==}
    case CsQueued{}: {==}
    case CsOpening{}: {==}
    case CsHeld{}: {==}
    case CsYielding{}: {==}
    case CsStuck{}: {==}

# promise: a server that was granted the card, and one whose engine is on it, have the turn.
# harm: a granted server that never gets its turn keeps its requests waiting with the card in hand.
# catches: CsHeld not counted as having the turn
law cs_turn_of_granted_and_held:
  {Bool.and(cs_has_turn(cs_step(CsQueued{}, CsEvGranted{})), cs_has_turn(cs_step(CsOpening{}, CsEvLoaded{}))) == True{} : Bool}

def cs_turn_of_granted_and_held():
  {==}

# promise: a server that no request waits for wants no ticket, so it neither joins nor stays in the queue.
# harm: a ticket with nobody behind it takes the card from an agent and serves no one.
# catches: the request count ignored (an idle server queues)
law cs_no_ticket_without_request:
  for blocked: Bool
  for parked: Bool
  for stopping: Bool
  {cs_wants_ticket(0n, blocked, parked, stopping) == False{} : Bool}

def cs_no_ticket_without_request(blocked, parked, stopping):
  {==}

def cs_no_ticket.or(+w: Nat, blocked: Bool, parked: Bool, stopping: Bool, e: {Bool.or(parked, stopping) == True{} : Bool}) -> {cs_wants_ticket(w, blocked, parked, stopping) == False{} : Bool}:
  %Equal.sym(Bool, Bool.or(parked, stopping), True{}, e) : {Bool.and(Nat.is_gt(w, 0n), Bool.not(Bool.or(blocked, _))) == False{} : Bool}
  %Equal.sym(Bool, Bool.or(blocked, True{}), True{}, G.g_bool_or_true_r(blocked)) : {Bool.and(Nat.is_gt(w, 0n), Bool.not(_)) == False{} : Bool}
  G.g_bool_and_false_r(Nat.is_gt(w, 0n))

# promise: a server that is parked or stopping wants no ticket, however many requests wait.
# harm: a server that queues after the owner parked it takes the card back from the job it was parked for.
# catches: the parked switch ignored
law cs_no_ticket_when_parked:
  for +w: Nat
  for +blocked: Bool
  for +b: Bool
  {Bool.or(cs_wants_ticket(w, blocked, True{}, b), cs_wants_ticket(w, blocked, b, True{})) == False{} : Bool}

def cs_no_ticket_when_parked(w, blocked, b):
  %Equal.sym(Bool, cs_wants_ticket(w, blocked, True{}, b), False{}, cs_no_ticket.or(w, blocked, True{}, b, {==})) : {Bool.or(_, cs_wants_ticket(w, blocked, b, True{})) == False{} : Bool}
  cs_no_ticket.or(w, blocked, b, True{}, G.g_bool_or_true_r(b))

# promise: in the pause after a refusal the server wants no ticket, so the requests that met the refusal fail with its reason first.
# harm: a server that queues again at once runs the queue tool in a loop against a card that a person has to look at.
# catches: the pause after a refusal ignored
law cs_no_ticket_after_refusal:
  for +w: Nat
  for parked: Bool
  for stopping: Bool
  {cs_wants_ticket(w, True{}, parked, stopping) == False{} : Bool}

def cs_no_ticket_after_refusal(w, parked, stopping):
  G.g_bool_and_false_r(Nat.is_gt(w, 0n))

# promise: a waiting request gets a ticket when the server is neither parked, nor stopping, nor in the pause after a refusal.
# harm: a request with no ticket waits forever.
# catches: the request count compared with 1 instead of 0 (a single request never queues)
law cs_request_wants_ticket:
  for +w: Nat
  {cs_wants_ticket(1n+w, False{}, False{}, False{}) == True{} : Bool}

def cs_request_wants_ticket(w):
  {==}

# promise: a granted card is never given back while an engine loads or a request still waits for it.
# harm: giving the grant back under a load closes the queue's protection while the device is being opened.
# catches: the load ignored (a slow load loses its grant)
law cs_never_abandons_in_use:
  for loading: Bool
  for +w: Nat
  for +t: Nat
  for +g: Nat
  {Bool.or(cs_abandons_open(True{}, w, t, g), cs_abandons_open(loading, 1n+w, t, g)) == False{} : Bool}

def cs_never_abandons_in_use(loading, w, t, g):
  match loading:
    case True{}: {==}
    case False{}: {==}

# promise: a fresh grant is kept for the grace time, so the request it was made for can start its load.
# harm: a grant given back at once sends the server round the queue without ever loading.
# catches: the grace time ignored
law cs_fresh_grant_stays:
  for loading: Bool
  for +w: Nat
  for +t: Nat
  for +d: Nat
  {cs_abandons_open(loading, w, t, Nat.add(t, 1n+d)) == False{} : Bool}

def cs_fresh_grant_stays(loading, w, t, d):
  %Equal.sym(Bool, Nat.is_le(Nat.add(t, 1n+d), t), False{}, G.g_nat_le_add_succ_false(t, d)) : {Bool.and(Bool.not(Bool.or(loading, Nat.is_gt(w, 0n))), _) == False{} : Bool}
  G.g_bool_and_false_r(Bool.not(Bool.or(loading, Nat.is_gt(w, 0n))))

# promise: a granted card that no load and no request uses is given back once the grace time has passed.
# harm: a grant nobody uses keeps every other job off the card.
# catches: the grace time compared the wrong way round (a grant is never given back)
law cs_unused_grant_returns:
  for +g: Nat
  for +e: Nat
  {cs_abandons_open(False{}, 0n, Nat.add(g, e), g) == True{} : Bool}

def cs_unused_grant_returns(g, e):
  L.nat_add_le_r(g, e)

# ============================================================================
# 6. Laws: the idle rules
# ============================================================================

# promise: the idle rules never release the card while a request runs.
# harm: releasing mid-request drops the request and closes the device with launches queued.
# catches: the running-request check dropped (a park or an idle rule releases mid-request)
law cs_never_releases_busy:
  for +st: CsState
  for +a: Nat
  for hold: Bool
  for park: Bool
  for +w: Nat
  for +i: Nat
  for +ws: Nat
  for +ys: Nat
  for +ps: Nat
  for +fs: Nat
  for +rs: Nat
  {cs_idle_action(st, 1n+a, hold, park, w, i, ws, ys, ps, fs, rs) == CsKeep{} : CsAction}

def cs_never_releases_busy(st, a, hold, park, w, i, ws, ys, ps, fs, rs):
  match st:
    case CsOff{}: {==}
    case CsQueued{}: {==}
    case CsOpening{}: {==}
    case CsHeld{}: {==}
    case CsYielding{}: {==}
    case CsStuck{}: {==}

# promise: only a server with the engine on the card releases on an idle rule (never while it loads, waits or releases).
# harm: a release during the load closes the device in the middle of its set-up.
# catches: CsOpening released like CsHeld
law cs_releases_only_held:
  for +st: CsState
  for +a: Nat
  for hold: Bool
  for park: Bool
  for +w: Nat
  for +i: Nat
  for +ws: Nat
  for +ys: Nat
  for +ps: Nat
  for +fs: Nat
  for +rs: Nat
  {Bool.and(Bool.not(cs_is_held(st)), cs_is_release(cs_idle_action(st, a, hold, park, w, i, ws, ys, ps, fs, rs))) == False{} : Bool}

def cs_releases_only_held(st, a, hold, park, w, i, ws, ys, ps, fs, rs):
  match st:
    case CsOff{}: {==}
    case CsQueued{}: {==}
    case CsOpening{}: {==}
    case CsHeld{}: {==}
    case CsYielding{}: {==}
    case CsStuck{}: {==}

# promise: an explicit park releases an engine that runs no request.
# harm: a park that does nothing leaves the card held when the owner asked for it back.
# catches: park ignored while hold is set
law cs_park_releases:
  for hold: Bool
  for +w: Nat
  for +i: Nat
  for +ws: Nat
  for +ys: Nat
  for +ps: Nat
  for +fs: Nat
  for +rs: Nat
  {cs_idle_action(CsHeld{}, 0n, hold, True{}, w, i, ws, ys, ps, fs, rs) == CsRelease{} : CsAction}

def cs_park_releases(hold, w, i, ws, ys, ps, fs, rs):
  {==}

# promise: hold keeps the card through every idle rule, a waiting job included (only an explicit park releases it).
# harm: a server that yields during a demo while hold is set drops the owner's conversation.
# catches: hold ignored when a waiter is due
law cs_hold_wins:
  for +st: CsState
  for +a: Nat
  for +w: Nat
  for +i: Nat
  for +ws: Nat
  for +ys: Nat
  for +ps: Nat
  for +fs: Nat
  for +rs: Nat
  {cs_idle_action(st, a, True{}, False{}, w, i, ws, ys, ps, fs, rs) == CsKeep{} : CsAction}

def cs_hold_wins(st, a, w, i, ws, ys, ps, fs, rs):
  match st a:
    case CsOff{} _: {==}
    case CsQueued{} _: {==}
    case CsOpening{} _: {==}
    case CsHeld{} 0n: {==}
    case CsHeld{} 1n+ap: {==}
    case CsYielding{} _: {==}
    case CsStuck{} _: {==}

def cs_no_waiter.free(hold: Bool, +i: Nat, +d: Nat, yd: Bool) -> {cs_free_action(False{}, hold, False{}, yd, cs_release_due(i, Nat.add(i, 1n+d))) == CsKeep{} : CsAction}:
  match hold:
    case True{}:
      {==}
    case False{}:
      +rs = Nat.add(i, 1n+d)
      %Equal.sym(Bool, Nat.is_le(rs, i), False{}, G.g_nat_le_add_succ_false(i, d)) : {cs_bool_action(Bool.or(Bool.and(False{}, yd), Bool.and(Nat.is_gt(rs, 0n), _))) == CsKeep{} : CsAction}
      %Equal.sym(Bool, Bool.and(Nat.is_gt(rs, 0n), False{}), False{}, G.g_bool_and_false_r(Nat.is_gt(rs, 0n))) : {cs_bool_action(Bool.or(Bool.and(False{}, yd), _)) == CsKeep{} : CsAction}
      {==}

# promise: with nobody waiting and no park asked for, the card is not released before the long release time.
# harm: a server that drops the card with nobody waiting costs the owner a full engine start for nothing.
# catches: the waiter check dropped (the yield time alone releases)
law cs_no_waiter_no_yield:
  for +st: CsState
  for +a: Nat
  for hold: Bool
  for +i: Nat
  for +ws: Nat
  for +ys: Nat
  for +ps: Nat
  for +fs: Nat
  for +d: Nat
  {cs_idle_action(st, a, hold, False{}, 0n, i, ws, ys, ps, fs, Nat.add(i, 1n+d)) == CsKeep{} : CsAction}

def cs_no_waiter_no_yield(st, a, hold, i, ws, ys, ps, fs, d):
  match st a:
    case CsOff{} _: {==}
    case CsQueued{} _: {==}
    case CsOpening{} _: {==}
    case CsHeld{} 0n:
      cs_no_waiter.free(hold, i, d, Nat.is_le(cs_yield_after(ys, ps, ws, fs), i))
    case CsHeld{} 1n+ap: {==}
    case CsYielding{} _: {==}
    case CsStuck{} _: {==}

def cs_release_off.free(hold: Bool, yd: Bool, +i: Nat) -> {cs_free_action(False{}, hold, False{}, yd, cs_release_due(i, 0n)) == CsKeep{} : CsAction}:
  match hold:
    case True{}:
      {==}
    case False{}:
      {==}

# promise: with the long release time 0 and nobody waiting, the idle rules keep the card however long it idles.
# harm: a 0 that is read as "release at once" drops the card after every request.
# catches: release_s compared without the zero test
law cs_release_off_keeps:
  for +st: CsState
  for +a: Nat
  for hold: Bool
  for +i: Nat
  for +ws: Nat
  for +ys: Nat
  for +ps: Nat
  for +fs: Nat
  {cs_idle_action(st, a, hold, False{}, 0n, i, ws, ys, ps, fs, 0n) == CsKeep{} : CsAction}

def cs_release_off_keeps(st, a, hold, i, ws, ys, ps, fs):
  match st a:
    case CsOff{} _: {==}
    case CsQueued{} _: {==}
    case CsOpening{} _: {==}
    case CsHeld{} 0n:
      cs_release_off.free(hold, Nat.is_le(cs_yield_after(ys, ps, ws, fs), i), i)
    case CsHeld{} 1n+ap: {==}
    case CsYielding{} _: {==}
    case CsStuck{} _: {==}

# ============================================================================
# 7. Laws: the lock and the waiter follow the queue
# ============================================================================

# promise: the server counts the queue's lock as its own only from the queue's grant on.
# harm: a server that thinks it holds a lock it was never granted gives back another job's lock when it unlocks.
# catches: CsQueued + CsEvCancel goes to CsYielding
law cs_lock_only_from_grant:
  for +s: CsState
  for +ev: CsEvent
  {Bool.and(Bool.and(Bool.not(cs_holds_lock(s)), cs_holds_lock(cs_step(s, ev))), Bool.not(cs_ev_is_grant(ev))) == False{} : Bool}

def cs_lock_only_from_grant(s, ev):
  match s ev:
    case CsOff{} CsEvWant{}: {==}
    case CsOff{} CsEvGranted{}: {==}
    case CsOff{} CsEvRefused{}: {==}
    case CsOff{} CsEvCancel{}: {==}
    case CsOff{} CsEvLoaded{}: {==}
    case CsOff{} CsEvLoadFailed{}: {==}
    case CsOff{} CsEvYield{}: {==}
    case CsOff{} CsEvReleased{}: {==}
    case CsOff{} CsEvReleaseStuck{}: {==}
    case CsOff{} CsEvRecheck{}: {==}
    case CsOff{} CsEvReopen{}: {==}
    case CsQueued{} CsEvWant{}: {==}
    case CsQueued{} CsEvGranted{}: {==}
    case CsQueued{} CsEvRefused{}: {==}
    case CsQueued{} CsEvCancel{}: {==}
    case CsQueued{} CsEvLoaded{}: {==}
    case CsQueued{} CsEvLoadFailed{}: {==}
    case CsQueued{} CsEvYield{}: {==}
    case CsQueued{} CsEvReleased{}: {==}
    case CsQueued{} CsEvReleaseStuck{}: {==}
    case CsQueued{} CsEvRecheck{}: {==}
    case CsQueued{} CsEvReopen{}: {==}
    case CsOpening{} CsEvWant{}: {==}
    case CsOpening{} CsEvGranted{}: {==}
    case CsOpening{} CsEvRefused{}: {==}
    case CsOpening{} CsEvCancel{}: {==}
    case CsOpening{} CsEvLoaded{}: {==}
    case CsOpening{} CsEvLoadFailed{}: {==}
    case CsOpening{} CsEvYield{}: {==}
    case CsOpening{} CsEvReleased{}: {==}
    case CsOpening{} CsEvReleaseStuck{}: {==}
    case CsOpening{} CsEvRecheck{}: {==}
    case CsOpening{} CsEvReopen{}: {==}
    case CsHeld{} CsEvWant{}: {==}
    case CsHeld{} CsEvGranted{}: {==}
    case CsHeld{} CsEvRefused{}: {==}
    case CsHeld{} CsEvCancel{}: {==}
    case CsHeld{} CsEvLoaded{}: {==}
    case CsHeld{} CsEvLoadFailed{}: {==}
    case CsHeld{} CsEvYield{}: {==}
    case CsHeld{} CsEvReleased{}: {==}
    case CsHeld{} CsEvReleaseStuck{}: {==}
    case CsHeld{} CsEvRecheck{}: {==}
    case CsHeld{} CsEvReopen{}: {==}
    case CsYielding{} CsEvWant{}: {==}
    case CsYielding{} CsEvGranted{}: {==}
    case CsYielding{} CsEvRefused{}: {==}
    case CsYielding{} CsEvCancel{}: {==}
    case CsYielding{} CsEvLoaded{}: {==}
    case CsYielding{} CsEvLoadFailed{}: {==}
    case CsYielding{} CsEvYield{}: {==}
    case CsYielding{} CsEvReleased{}: {==}
    case CsYielding{} CsEvReleaseStuck{}: {==}
    case CsYielding{} CsEvRecheck{}: {==}
    case CsYielding{} CsEvReopen{}: {==}
    case CsStuck{} CsEvWant{}: {==}
    case CsStuck{} CsEvGranted{}: {==}
    case CsStuck{} CsEvRefused{}: {==}
    case CsStuck{} CsEvCancel{}: {==}
    case CsStuck{} CsEvLoaded{}: {==}
    case CsStuck{} CsEvLoadFailed{}: {==}
    case CsStuck{} CsEvYield{}: {==}
    case CsStuck{} CsEvReleased{}: {==}
    case CsStuck{} CsEvReleaseStuck{}: {==}
    case CsStuck{} CsEvRecheck{}: {==}
    case CsStuck{} CsEvReopen{}: {==}

# promise: every path that ends the server's use of the card (a yield, a failed load, a grant that came too late, a repeated device check) gives the lock back once the device check passes.
# harm: a path that never unlocks keeps every other job off the card with nothing running on it.
# catches: CsHeld + CsEvYield stays CsHeld
law cs_release_paths_unlock:
  {Bool.and(Bool.and(cs_unlocks(cs_step(CsHeld{}, CsEvYield{}), CsEvReleased{}), cs_unlocks(cs_step(CsOpening{}, CsEvLoadFailed{}), CsEvReleased{})), Bool.and(cs_unlocks(cs_step(CsOff{}, CsEvGranted{}), CsEvReleased{}), cs_unlocks(cs_step(CsStuck{}, CsEvRecheck{}), CsEvReleased{}))) == True{} : Bool}

def cs_release_paths_unlock():
  {==}

# promise: an engine that finished loading is the held engine the idle rules look after.
# harm: a loaded engine in any other state is never yielded, or is dropped as soon as it is ready.
# catches: CsOpening + CsEvLoaded goes to CsYielding (a loaded engine dropped at once)
law cs_loaded_is_held:
  {cs_is_held(cs_step(CsOpening{}, CsEvLoaded{})) == True{} : Bool}

def cs_loaded_is_held():
  {==}

# promise: the shell starts a waiter only when the server had no ticket and has one after the transition.
# harm: a second waiter puts the server in the queue twice and takes a second grant.
# catches: cs_joins_queue reduced to the ticket after the transition (a waiting server joins again)
law cs_joins_only_new:
  for +s: CsState
  for +ev: CsEvent
  {Bool.and(cs_joins_queue(s, ev), Bool.not(Bool.and(Bool.not(cs_has_ticket(s)), cs_has_ticket(cs_step(s, ev))))) == False{} : Bool}

def cs_joins_only_new(s, ev):
  match s ev:
    case CsOff{} CsEvWant{}: {==}
    case CsOff{} CsEvGranted{}: {==}
    case CsOff{} CsEvRefused{}: {==}
    case CsOff{} CsEvCancel{}: {==}
    case CsOff{} CsEvLoaded{}: {==}
    case CsOff{} CsEvLoadFailed{}: {==}
    case CsOff{} CsEvYield{}: {==}
    case CsOff{} CsEvReleased{}: {==}
    case CsOff{} CsEvReleaseStuck{}: {==}
    case CsOff{} CsEvRecheck{}: {==}
    case CsOff{} CsEvReopen{}: {==}
    case CsQueued{} CsEvWant{}: {==}
    case CsQueued{} CsEvGranted{}: {==}
    case CsQueued{} CsEvRefused{}: {==}
    case CsQueued{} CsEvCancel{}: {==}
    case CsQueued{} CsEvLoaded{}: {==}
    case CsQueued{} CsEvLoadFailed{}: {==}
    case CsQueued{} CsEvYield{}: {==}
    case CsQueued{} CsEvReleased{}: {==}
    case CsQueued{} CsEvReleaseStuck{}: {==}
    case CsQueued{} CsEvRecheck{}: {==}
    case CsQueued{} CsEvReopen{}: {==}
    case CsOpening{} CsEvWant{}: {==}
    case CsOpening{} CsEvGranted{}: {==}
    case CsOpening{} CsEvRefused{}: {==}
    case CsOpening{} CsEvCancel{}: {==}
    case CsOpening{} CsEvLoaded{}: {==}
    case CsOpening{} CsEvLoadFailed{}: {==}
    case CsOpening{} CsEvYield{}: {==}
    case CsOpening{} CsEvReleased{}: {==}
    case CsOpening{} CsEvReleaseStuck{}: {==}
    case CsOpening{} CsEvRecheck{}: {==}
    case CsOpening{} CsEvReopen{}: {==}
    case CsHeld{} CsEvWant{}: {==}
    case CsHeld{} CsEvGranted{}: {==}
    case CsHeld{} CsEvRefused{}: {==}
    case CsHeld{} CsEvCancel{}: {==}
    case CsHeld{} CsEvLoaded{}: {==}
    case CsHeld{} CsEvLoadFailed{}: {==}
    case CsHeld{} CsEvYield{}: {==}
    case CsHeld{} CsEvReleased{}: {==}
    case CsHeld{} CsEvReleaseStuck{}: {==}
    case CsHeld{} CsEvRecheck{}: {==}
    case CsHeld{} CsEvReopen{}: {==}
    case CsYielding{} CsEvWant{}: {==}
    case CsYielding{} CsEvGranted{}: {==}
    case CsYielding{} CsEvRefused{}: {==}
    case CsYielding{} CsEvCancel{}: {==}
    case CsYielding{} CsEvLoaded{}: {==}
    case CsYielding{} CsEvLoadFailed{}: {==}
    case CsYielding{} CsEvYield{}: {==}
    case CsYielding{} CsEvReleased{}: {==}
    case CsYielding{} CsEvReleaseStuck{}: {==}
    case CsYielding{} CsEvRecheck{}: {==}
    case CsYielding{} CsEvReopen{}: {==}
    case CsStuck{} CsEvWant{}: {==}
    case CsStuck{} CsEvGranted{}: {==}
    case CsStuck{} CsEvRefused{}: {==}
    case CsStuck{} CsEvCancel{}: {==}
    case CsStuck{} CsEvLoaded{}: {==}
    case CsStuck{} CsEvLoadFailed{}: {==}
    case CsStuck{} CsEvYield{}: {==}
    case CsStuck{} CsEvReleased{}: {==}
    case CsStuck{} CsEvReleaseStuck{}: {==}
    case CsStuck{} CsEvRecheck{}: {==}
    case CsStuck{} CsEvReopen{}: {==}

# promise: the shell stops the waiter only when the server had a ticket and has none after the transition.
# harm: a waiter stopped while the server still counts on its ticket leaves requests waiting for a grant that never comes.
# catches: cs_leaves_queue reduced to having a ticket before the transition
law cs_leaves_only_gone:
  for +s: CsState
  for +ev: CsEvent
  {Bool.and(cs_leaves_queue(s, ev), Bool.not(Bool.and(cs_has_ticket(s), Bool.not(cs_has_ticket(cs_step(s, ev)))))) == False{} : Bool}

def cs_leaves_only_gone(s, ev):
  match s ev:
    case CsOff{} CsEvWant{}: {==}
    case CsOff{} CsEvGranted{}: {==}
    case CsOff{} CsEvRefused{}: {==}
    case CsOff{} CsEvCancel{}: {==}
    case CsOff{} CsEvLoaded{}: {==}
    case CsOff{} CsEvLoadFailed{}: {==}
    case CsOff{} CsEvYield{}: {==}
    case CsOff{} CsEvReleased{}: {==}
    case CsOff{} CsEvReleaseStuck{}: {==}
    case CsOff{} CsEvRecheck{}: {==}
    case CsOff{} CsEvReopen{}: {==}
    case CsQueued{} CsEvWant{}: {==}
    case CsQueued{} CsEvGranted{}: {==}
    case CsQueued{} CsEvRefused{}: {==}
    case CsQueued{} CsEvCancel{}: {==}
    case CsQueued{} CsEvLoaded{}: {==}
    case CsQueued{} CsEvLoadFailed{}: {==}
    case CsQueued{} CsEvYield{}: {==}
    case CsQueued{} CsEvReleased{}: {==}
    case CsQueued{} CsEvReleaseStuck{}: {==}
    case CsQueued{} CsEvRecheck{}: {==}
    case CsQueued{} CsEvReopen{}: {==}
    case CsOpening{} CsEvWant{}: {==}
    case CsOpening{} CsEvGranted{}: {==}
    case CsOpening{} CsEvRefused{}: {==}
    case CsOpening{} CsEvCancel{}: {==}
    case CsOpening{} CsEvLoaded{}: {==}
    case CsOpening{} CsEvLoadFailed{}: {==}
    case CsOpening{} CsEvYield{}: {==}
    case CsOpening{} CsEvReleased{}: {==}
    case CsOpening{} CsEvReleaseStuck{}: {==}
    case CsOpening{} CsEvRecheck{}: {==}
    case CsOpening{} CsEvReopen{}: {==}
    case CsHeld{} CsEvWant{}: {==}
    case CsHeld{} CsEvGranted{}: {==}
    case CsHeld{} CsEvRefused{}: {==}
    case CsHeld{} CsEvCancel{}: {==}
    case CsHeld{} CsEvLoaded{}: {==}
    case CsHeld{} CsEvLoadFailed{}: {==}
    case CsHeld{} CsEvYield{}: {==}
    case CsHeld{} CsEvReleased{}: {==}
    case CsHeld{} CsEvReleaseStuck{}: {==}
    case CsHeld{} CsEvRecheck{}: {==}
    case CsHeld{} CsEvReopen{}: {==}
    case CsYielding{} CsEvWant{}: {==}
    case CsYielding{} CsEvGranted{}: {==}
    case CsYielding{} CsEvRefused{}: {==}
    case CsYielding{} CsEvCancel{}: {==}
    case CsYielding{} CsEvLoaded{}: {==}
    case CsYielding{} CsEvLoadFailed{}: {==}
    case CsYielding{} CsEvYield{}: {==}
    case CsYielding{} CsEvReleased{}: {==}
    case CsYielding{} CsEvReleaseStuck{}: {==}
    case CsYielding{} CsEvRecheck{}: {==}
    case CsYielding{} CsEvReopen{}: {==}
    case CsStuck{} CsEvWant{}: {==}
    case CsStuck{} CsEvGranted{}: {==}
    case CsStuck{} CsEvRefused{}: {==}
    case CsStuck{} CsEvCancel{}: {==}
    case CsStuck{} CsEvLoaded{}: {==}
    case CsStuck{} CsEvLoadFailed{}: {==}
    case CsStuck{} CsEvYield{}: {==}
    case CsStuck{} CsEvReleased{}: {==}
    case CsStuck{} CsEvReleaseStuck{}: {==}
    case CsStuck{} CsEvRecheck{}: {==}
    case CsStuck{} CsEvReopen{}: {==}

# ============================================================================
# 8. Laws: the idle rules' two sides
# ============================================================================

# The long release time is either off (0) or not yet reached.
def cs_not_yet(off: Bool, +i: Nat, +d: Nat) -> Nat:
  Bool.pick(Nat, off, 0n, Nat.add(i, 1n+d))

def cs_not_yet_due(off: Bool, +i: Nat, +d: Nat) -> {cs_release_due(i, cs_not_yet(off, i, d)) == False{} : Bool}:
  match off:
    case True{}:
      {==}
    case False{}:
      +rs = Nat.add(i, 1n+d)
      %Equal.sym(Bool, Nat.is_le(rs, i), False{}, G.g_nat_le_add_succ_false(i, d)) : {Bool.and(Nat.is_gt(rs, 0n), _) == False{} : Bool}
      G.g_bool_and_false_r(Nat.is_gt(rs, 0n))

def cs_keeps.free(hold: Bool, waited: Bool, yd: Bool, eyd: {yd == False{} : Bool}, rd: Bool, erd: {rd == False{} : Bool}) -> {cs_free_action(False{}, hold, waited, yd, rd) == CsKeep{} : CsAction}:
  match hold:
    case True{}:
      {==}
    case False{}:
      %Equal.sym(Bool, yd, False{}, eyd) : {cs_bool_action(Bool.or(Bool.and(waited, _), rd)) == CsKeep{} : CsAction}
      %Equal.sym(Bool, Bool.and(waited, False{}), False{}, G.g_bool_and_false_r(waited)) : {cs_bool_action(Bool.or(_, rd)) == CsKeep{} : CsAction}
      %Equal.sym(Bool, rd, False{}, erd) : {cs_bool_action(Bool.or(False{}, _)) == CsKeep{} : CsAction}
      {==}

# promise: with the fairness rule off, a waiting job does not take the card before the server has idled the yield time.
# harm: a yield in the middle of a conversation costs the owner a full engine start between two messages.
# catches: the waiting job alone yields (the yield time ignored)
law cs_no_early_yield:
  for +st: CsState
  for +a: Nat
  for hold: Bool
  for +w: Nat
  for +i: Nat
  for +ws: Nat
  for +y: Nat
  for +ps: Nat
  for +off: Bool
  for +d: Nat
  {cs_idle_action(st, a, hold, False{}, w, i, ws, Nat.add(i, 1n+y), ps, 0n, Bool.pick(Nat, off, 0n, Nat.add(i, 1n+d))) == CsKeep{} : CsAction}

def cs_no_early_yield(st, a, hold, w, i, ws, y, ps, off, d):
  match st a:
    case CsOff{} _: {==}
    case CsQueued{} _: {==}
    case CsOpening{} _: {==}
    case CsHeld{} 0n:
      cs_keeps.free(hold, Nat.is_gt(w, 0n), Nat.is_le(Nat.add(i, 1n+y), i), G.g_nat_le_add_succ_false(i, y), cs_release_due(i, cs_not_yet(off, i, d)), cs_not_yet_due(off, i, d))
    case CsHeld{} 1n+ap: {==}
    case CsYielding{} _: {==}
    case CsStuck{} _: {==}

def cs_release_by.due(+r: Nat, +e: Nat) -> {cs_release_due(Nat.add(1n+r, e), 1n+r) == True{} : Bool}:
  L.nat_add_le_r(1n+r, e)

def cs_release_by.or(a: Bool) -> {Bool.or(a, True{}) == True{} : Bool}:
  G.g_bool_or_true_r(a)

# promise: with the long release time set, an idle engine with no hold releases the card once it has idled that long, whoever waits.
# harm: a release rule that never fires keeps the card through the night when an agent could have used it.
# catches: the release time compared with the zero test inverted (release_s < 0)
law cs_released_by_release_time:
  for +w: Nat
  for +r: Nat
  for +e: Nat
  for +ws: Nat
  for +ys: Nat
  for +ps: Nat
  for +fs: Nat
  {cs_idle_action(CsHeld{}, 0n, False{}, False{}, w, Nat.add(1n+r, e), ws, ys, ps, fs, 1n+r) == CsRelease{} : CsAction}

def cs_released_by_release_time(w, r, e, ws, ys, ps, fs):
  +i = Nat.add(1n+r, e)
  +yd = Nat.is_le(cs_yield_after(ys, ps, ws, fs), i)
  +wd = Nat.is_gt(w, 0n)
  %Equal.sym(Bool, cs_release_due(i, 1n+r), True{}, cs_release_by.due(r, e)) : {cs_bool_action(Bool.or(Bool.and(wd, yd), _)) == CsRelease{} : CsAction}
  %Equal.sym(Bool, Bool.or(Bool.and(wd, yd), True{}), True{}, cs_release_by.or(Bool.and(wd, yd))) : {cs_bool_action(_) == CsRelease{} : CsAction}
  {==}

def cs_min_above(+i: Nat, +y: Nat, +p: Nat) -> {Nat.is_le(Nat.min(Nat.add(i, 1n+y), Nat.add(i, 1n+p)), i) == False{} : Bool}:
  match i:
    case 0n:
      {==}
    case 1n+ip:
      cs_min_above(ip, y, p)

def cs_after_above.aux(+i: Nat, +y: Nat, +p: Nat, b: Bool) -> {Nat.is_le(cs_yield_after_on(b, Nat.add(i, 1n+y), Nat.add(i, 1n+p)), i) == False{} : Bool}:
  match b:
    case True{}:
      cs_min_above(i, y, p)
    case False{}:
      G.g_nat_le_add_succ_false(i, y)

# promise: however long a job has waited, it does not take the card before the server has idled the shorter of the yield time and the fairness pause.
# harm: a yield right after every reply interrupts the owner's conversation at each turn.
# catches: the fairness rule yielding at 0 idle seconds
law cs_no_yield_before_pause:
  for +st: CsState
  for +a: Nat
  for hold: Bool
  for +w: Nat
  for +i: Nat
  for +ws: Nat
  for +y: Nat
  for +p: Nat
  for +fs: Nat
  for +off: Bool
  for +d: Nat
  {cs_idle_action(st, a, hold, False{}, w, i, ws, Nat.add(i, 1n+y), Nat.add(i, 1n+p), fs, Bool.pick(Nat, off, 0n, Nat.add(i, 1n+d))) == CsKeep{} : CsAction}

def cs_no_yield_before_pause(st, a, hold, w, i, ws, y, p, fs, off, d):
  match st a:
    case CsOff{} _: {==}
    case CsQueued{} _: {==}
    case CsOpening{} _: {==}
    case CsHeld{} 0n:
      +ys = Nat.add(i, 1n+y)
      +ps = Nat.add(i, 1n+p)
      +yd = Nat.is_le(cs_yield_after(ys, ps, ws, fs), i)
      cs_keeps.free(hold, Nat.is_gt(w, 0n), yd, cs_after_above.aux(i, y, p, cs_fair_due(ws, fs)), cs_release_due(i, cs_not_yet(off, i, d)), cs_not_yet_due(off, i, d))
    case CsHeld{} 1n+ap: {==}
    case CsYielding{} _: {==}
    case CsStuck{} _: {==}

# promise: a waiting job gets the card once the server has idled the yield time, unless hold is set.
# harm: a yield rule that never fires lets one chat keep every agent off the card.
# catches: the fairness rule raising the yield time above yield_s (max in place of min)
law cs_waiter_gets_card:
  for +w: Nat
  for +e: Nat
  for +ws: Nat
  for +ys: Nat
  for +ps: Nat
  for +fs: Nat
  for +rs: Nat
  {cs_idle_action(CsHeld{}, 0n, False{}, False{}, 1n+w, Nat.add(ys, e), ws, ys, ps, fs, rs) == CsRelease{} : CsAction}

def cs_waiter_gets_card(w, e, ws, ys, ps, fs, rs):
  +af = cs_yield_after(ys, ps, ws, fs)
  +le = L.nat_le_trans(af, ys, Nat.add(ys, e), cs_after_le(ys, ps, ws, fs), L.nat_add_le_r(ys, e))
  %Equal.sym(Bool, Nat.is_le(af, Nat.add(ys, e)), True{}, le) : {cs_bool_action(Bool.or(Bool.and(True{}, _), cs_release_due(Nat.add(ys, e), rs))) == CsRelease{} : CsAction}
  {==}

# promise: with the fairness rule on, a job that has waited the fairness time gets the card once the server has idled the fairness pause, unless hold is set.
# harm: a fairness rule that never shortens the wait leaves an agent waiting behind a chat that keeps going.
# catches: the fairness rule ignored (always the yield time)
law cs_fair_waiter_gets_card:
  for +w: Nat
  for +e: Nat
  for +f: Nat
  for +g: Nat
  for +ys: Nat
  for +ps: Nat
  for +rs: Nat
  {cs_idle_action(CsHeld{}, 0n, False{}, False{}, 1n+w, Nat.add(ps, e), Nat.add(1n+f, g), ys, ps, 1n+f, rs) == CsRelease{} : CsAction}

def cs_fair_waiter_gets_card(w, e, f, g, ys, ps, rs):
  +i = Nat.add(ps, e)
  +ws = Nat.add(1n+f, g)
  +le = L.nat_le_trans(Nat.min(ys, ps), ps, i, L.nat_min_le_r(ys, ps), L.nat_add_le_r(ps, e))
  %Equal.sym(Bool, Nat.is_le(1n+f, ws), True{}, L.nat_add_le_r(1n+f, g)) : {cs_bool_action(Bool.or(Bool.and(True{}, Nat.is_le(cs_yield_after_on(Bool.and(Nat.is_gt(1n+f, 0n), _), ys, ps), i)), cs_release_due(i, rs))) == CsRelease{} : CsAction}
  %Equal.sym(Bool, Nat.is_le(Nat.min(ys, ps), i), True{}, le) : {cs_bool_action(Bool.or(Bool.and(True{}, _), cs_release_due(i, rs))) == CsRelease{} : CsAction}
  {==}

def cs_not_fair_yet(+i: Nat, +y: Nat, +ps: Nat, +ws: Nat, +k: Nat) -> {Nat.is_le(cs_yield_after(Nat.add(i, 1n+y), ps, ws, Nat.add(ws, 1n+k)), i) == False{} : Bool}:
  +ys = Nat.add(i, 1n+y)
  +fs = Nat.add(ws, 1n+k)
  %Equal.sym(Bool, Nat.is_le(fs, ws), False{}, G.g_nat_le_add_succ_false(ws, k)) : {Nat.is_le(cs_yield_after_on(Bool.and(Nat.is_gt(fs, 0n), _), ys, ps), i) == False{} : Bool}
  %Equal.sym(Bool, Bool.and(Nat.is_gt(fs, 0n), False{}), False{}, G.g_bool_and_false_r(Nat.is_gt(fs, 0n))) : {Nat.is_le(cs_yield_after_on(_, ys, ps), i) == False{} : Bool}
  G.g_nat_le_add_succ_false(i, y)

# promise: a job that has not yet waited the fairness time does not take the card before the server has idled the full yield time.
# harm: a fairness rule that applies from the start makes the yield time of the conversation meaningless.
# catches: the waited time ignored (the pause applies to every waiter)
law cs_no_pause_before_fair_wait:
  for +st: CsState
  for +a: Nat
  for hold: Bool
  for +w: Nat
  for +i: Nat
  for +ws: Nat
  for +k: Nat
  for +y: Nat
  for +ps: Nat
  for +off: Bool
  for +d: Nat
  {cs_idle_action(st, a, hold, False{}, w, i, ws, Nat.add(i, 1n+y), ps, Nat.add(ws, 1n+k), Bool.pick(Nat, off, 0n, Nat.add(i, 1n+d))) == CsKeep{} : CsAction}

def cs_no_pause_before_fair_wait(st, a, hold, w, i, ws, k, y, ps, off, d):
  match st a:
    case CsOff{} _: {==}
    case CsQueued{} _: {==}
    case CsOpening{} _: {==}
    case CsHeld{} 0n:
      +yd = Nat.is_le(cs_yield_after(Nat.add(i, 1n+y), ps, ws, Nat.add(ws, 1n+k)), i)
      cs_keeps.free(hold, Nat.is_gt(w, 0n), yd, cs_not_fair_yet(i, y, ps, ws, k), cs_release_due(i, cs_not_yet(off, i, d)), cs_not_yet_due(off, i, d))
    case CsHeld{} 1n+ap: {==}
    case CsYielding{} _: {==}
    case CsStuck{} _: {==}
