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

def cs_is_stuck(s: CsState) -> Bool:
  match s:
    case CsStuck{}:
      True{}
    case _:
      False{}

def cs_ev_is_want(ev: CsEvent) -> Bool:
  match ev:
    case CsEvWant{}:
      True{}
    case _:
      False{}

def cs_ev_is_loaded(ev: CsEvent) -> Bool:
  match ev:
    case CsEvLoaded{}:
      True{}
    case _:
      False{}

def cs_ev_is_recheck(ev: CsEvent) -> Bool:
  match ev:
    case CsEvRecheck{}:
      True{}
    case _:
      False{}

def cs_ev_is_release_stuck(ev: CsEvent) -> Bool:
  match ev:
    case CsEvReleaseStuck{}:
      True{}
    case _:
      False{}

def cs_ev_ends_ticket(ev: CsEvent) -> Bool:
  match ev:
    case CsEvGranted{}:
      True{}
    case CsEvCancel{}:
      True{}
    case CsEvRefused{}:
      True{}
    case _:
      False{}

def cs_ev_ends_use(ev: CsEvent) -> Bool:
  match ev:
    case CsEvLoadFailed{}:
      True{}
    case CsEvYield{}:
      True{}
    case _:
      False{}

def cs_ev_ends_load(ev: CsEvent) -> Bool:
  match ev:
    case CsEvLoaded{}:
      True{}
    case CsEvLoadFailed{}:
      True{}
    case _:
      False{}

def cs_ev_ends_held(ev: CsEvent) -> Bool:
  match ev:
    case CsEvYield{}:
      True{}
    case CsEvReopen{}:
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
# parked, not stopping, not in the pause after a refusal (`blocked`: the requests that met the
# refusal have not all failed yet) and its last waiter is not still ending (`leaving`). A server
# that queues and no longer wants a ticket leaves.
def cs_wants_ticket(+wanted: Nat, blocked: Bool, leaving: Bool, parked: Bool, stopping: Bool) -> Bool:
  Bool.and(Nat.is_gt(wanted, 0n), Bool.not(Bool.or(Bool.or(blocked, leaving), Bool.or(parked, stopping))))

# The server is closing: parked, stopping, or its lock was lost. It loads nothing any more.
def cs_closing(parked: Bool, stopping: Bool, lost: Bool) -> Bool:
  Bool.or(parked, Bool.or(stopping, lost))

# A grant is given back: no load runs, and the server is closing, or no request waits and `grace_s`
# passed since the grant.
def cs_abandons_open(loading: Bool, +wanted: Nat, +since_s: Nat, +grace_s: Nat, parked: Bool, stopping: Bool, lost: Bool) -> Bool:
  Bool.and(Bool.not(loading), Bool.or(cs_closing(parked, stopping, lost), Bool.and(Bool.not(Nat.is_gt(wanted, 0n)), Nat.is_le(grace_s, since_s))))

# The device is free: no compute context on it and none being released.
def cs_device_free(active: Bool, in_release: Bool) -> Bool:
  Bool.not(Bool.or(active, in_release))

# The load may open the device: the server's turn to open, the server not closing, the device free.
def cs_may_load(+s: CsState, parked: Bool, stopping: Bool, lost: Bool, active: Bool, in_release: Bool) -> Bool:
  Bool.and(cs_may_open(s), Bool.and(Bool.not(cs_closing(parked, stopping, lost)), cs_device_free(active, in_release)))

# A held server whose old engine is gone may load another model without queueing again: the server
# not closing, the device free.
def cs_may_reopen(+s: CsState, parked: Bool, stopping: Bool, lost: Bool, active: Bool, in_release: Bool) -> Bool:
  Bool.and(cs_is_held(s), Bool.and(Bool.not(cs_closing(parked, stopping, lost)), cs_device_free(active, in_release)))

# The waiter ended with the grant: its exit says so, or the queue lists this server as the holder
# (a waiter stopped between the grant and its exit).
def cs_granted(exit_ok: Bool, listed: Bool) -> Bool:
  Bool.or(exit_ok, listed)

# The queue's lock may be given back now: the release is this state's next step, and the device is
# free (`free` false also when the device cannot be asked).
def cs_may_unlock(+s: CsState, free: Bool) -> Bool:
  Bool.and(cs_unlocks(s, CsEvReleased{}), free)

# A release is complete: the queue no longer lists this server as the holder (it took the lock back,
# or the lock was broken from outside: then what is on the device is not this server's).
def cs_release_done(free: Bool, listed: Bool) -> Bool:
  Bool.not(listed)

# The lock is lost: a renewal failed and the queue does not list this server as the holder.
def cs_lock_lost(renewed: Bool, listed: Bool) -> Bool:
  Bool.and(Bool.not(renewed), Bool.not(listed))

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
# `park`: a park is asked for, or the lock was lost; `waiters`: other tickets in the queue; `idle_s`:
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

# promise: the server's turn starts only when the queue grants a waiting server the card.
# harm: a server that counts as on the card after its engine was dropped serves on a device another job may open.
# catches: CsYielding + CsEvReleaseStuck goes to CsHeld (a failed release counts as loaded)
law cs_use_starts_only_at_grant:
  for +s: CsState
  for +ev: CsEvent
  {Bool.and(Bool.and(Bool.not(cs_has_turn(s)), cs_has_turn(cs_step(s, ev))), Bool.not(Bool.and(cs_has_ticket(s), cs_ev_is_grant(ev)))) == False{} : Bool}

def cs_use_starts_only_at_grant(s, ev):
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

# promise: a server in its turn leaves it only when the load failed or the engine is given up.
# harm: an engine dropped for an unrelated event interrupts a running reply.
# catches: CsHeld + CsEvCancel goes to CsYielding (a cancelled request drops the loaded engine)
law cs_use_ends_only_by_release:
  for +s: CsState
  for +ev: CsEvent
  {Bool.and(Bool.and(cs_has_turn(s), Bool.not(cs_has_turn(cs_step(s, ev)))), Bool.not(cs_ev_ends_use(ev))) == False{} : Bool}

def cs_use_ends_only_by_release(s, ev):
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

# promise: an engine counts as held only once its load finished.
# harm: the idle rules would drop an engine in the middle of its load.
# catches: CsOpening + CsEvWant goes to CsHeld
law cs_held_only_when_loaded:
  for +s: CsState
  for +ev: CsEvent
  {Bool.and(Bool.and(Bool.not(cs_is_held(s)), cs_is_held(cs_step(s, ev))), Bool.not(cs_ev_is_loaded(ev))) == False{} : Bool}

def cs_held_only_when_loaded(s, ev):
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

# promise: the server joins the queue only when a request asks for the card.
# harm: a ticket with nobody behind it takes the card from an agent.
# catches: CsOff + CsEvCancel goes to CsQueued
law cs_joins_only_on_want:
  for +s: CsState
  for +ev: CsEvent
  {Bool.and(cs_joins_queue(s, ev), Bool.not(cs_ev_is_want(ev))) == False{} : Bool}

def cs_joins_only_on_want(s, ev):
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

# promise: a waiting server's ticket ends only with the grant, a refusal or a cancel.
# harm: a request loses its place in line and starts again at the end.
# catches: CsQueued + CsEvWant goes to CsOff (a second request drops the ticket)
law cs_leaves_only_by_queue_events:
  for +s: CsState
  for +ev: CsEvent
  {Bool.and(cs_leaves_queue(s, ev), Bool.not(cs_ev_ends_ticket(ev))) == False{} : Bool}

def cs_leaves_only_by_queue_events(s, ev):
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

# promise: whenever the server's ticket goes, its waiter is stopped.
# harm: a waiter left running can be granted the card again behind the server's back.
# catches: the waiter not stopped on the grant (cs_leaves_queue false for CsEvGranted)
law cs_gone_ticket_stops_waiter:
  for +s: CsState
  for +ev: CsEvent
  {Bool.and(Bool.not(cs_leaves_queue(s, ev)), Bool.and(cs_has_ticket(s), Bool.not(cs_has_ticket(cs_step(s, ev))))) == False{} : Bool}

def cs_gone_ticket_stops_waiter(s, ev):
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

# promise: the server is stuck only after a release that did not complete.
# harm: a server that calls itself stuck refuses requests with the card free.
# catches: CsHeld + CsEvWant goes to CsStuck
law cs_stuck_only_after_failed_release:
  for +s: CsState
  for +ev: CsEvent
  {Bool.and(Bool.and(Bool.not(cs_is_stuck(s)), cs_is_stuck(cs_step(s, ev))), Bool.not(cs_ev_is_release_stuck(ev))) == False{} : Bool}

def cs_stuck_only_after_failed_release(s, ev):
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

# promise: a stuck server goes on only after the device was looked at again.
# harm: a release that goes on without a new look gives the card away over a busy device, or is never finished.
# catches: CsStuck + CsEvWant goes to CsYielding
law cs_stuck_left_only_by_recheck:
  for +s: CsState
  for +ev: CsEvent
  {Bool.and(Bool.and(cs_is_stuck(s), Bool.not(cs_is_stuck(cs_step(s, ev)))), Bool.not(cs_ev_is_recheck(ev))) == False{} : Bool}

def cs_stuck_left_only_by_recheck(s, ev):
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

# promise: after a release that did not complete the server keeps the lock, has no turn and waits for the next look at the device.
# harm: a lock given back over a busy device lets the next job open it on top; one that is never looked at again is never given back.
# catches: CsYielding + CsEvReleaseStuck stays CsYielding (nothing looks at the device again)
law cs_failed_release_is_stuck:
  {Bool.and(cs_is_stuck(cs_step(CsYielding{}, CsEvReleaseStuck{})), Bool.and(cs_holds_lock(cs_step(CsYielding{}, CsEvReleaseStuck{})), Bool.not(cs_has_turn(cs_step(CsYielding{}, CsEvReleaseStuck{}))))) == True{} : Bool}

def cs_failed_release_is_stuck():
  {==}

# promise: a release that failed once is finished after a good look at the device.
# harm: the card stays with a server that no longer uses it.
# catches: CsYielding + CsEvReleaseStuck goes to CsHeld (the recheck then finds nothing to release)
law cs_failed_release_recovers:
  {cs_unlocks(cs_step(cs_step(CsYielding{}, CsEvReleaseStuck{}), CsEvRecheck{}), CsEvReleased{}) == True{} : Bool}

def cs_failed_release_recovers():
  {==}

# promise: `cs_is_yielding` holds for the state CsYielding and for nothing else.
# harm: a wider or narrower predicate quietly weakens every law stated with it.
# catches: `cs_is_yielding` true for every constructor
law cs_is_yielding_means:
  {Bool.and(Bool.not(cs_is_yielding(CsOff{})), Bool.and(Bool.not(cs_is_yielding(CsQueued{})), Bool.and(Bool.not(cs_is_yielding(CsOpening{})), Bool.and(Bool.not(cs_is_yielding(CsHeld{})), Bool.and(cs_is_yielding(CsYielding{}), Bool.not(cs_is_yielding(CsStuck{}))))))) == True{} : Bool}

def cs_is_yielding_means():
  {==}

# promise: `cs_is_held` holds for the state CsHeld and for nothing else.
# harm: a wider or narrower predicate quietly weakens every law stated with it.
# catches: `cs_is_held` true for every constructor
law cs_is_held_means:
  {Bool.and(Bool.not(cs_is_held(CsOff{})), Bool.and(Bool.not(cs_is_held(CsQueued{})), Bool.and(Bool.not(cs_is_held(CsOpening{})), Bool.and(cs_is_held(CsHeld{}), Bool.and(Bool.not(cs_is_held(CsYielding{})), Bool.not(cs_is_held(CsStuck{}))))))) == True{} : Bool}

def cs_is_held_means():
  {==}

# promise: `cs_is_opening` holds for the state CsOpening and for nothing else.
# harm: a wider or narrower predicate quietly weakens every law stated with it.
# catches: `cs_is_opening` true for every constructor
law cs_is_opening_means:
  {Bool.and(Bool.not(cs_is_opening(CsOff{})), Bool.and(Bool.not(cs_is_opening(CsQueued{})), Bool.and(cs_is_opening(CsOpening{}), Bool.and(Bool.not(cs_is_opening(CsHeld{})), Bool.and(Bool.not(cs_is_opening(CsYielding{})), Bool.not(cs_is_opening(CsStuck{}))))))) == True{} : Bool}

def cs_is_opening_means():
  {==}

# promise: `cs_is_stuck` holds for the state CsStuck and for nothing else.
# harm: a wider or narrower predicate quietly weakens every law stated with it.
# catches: `cs_is_stuck` true for every constructor
law cs_is_stuck_means:
  {Bool.and(Bool.not(cs_is_stuck(CsOff{})), Bool.and(Bool.not(cs_is_stuck(CsQueued{})), Bool.and(Bool.not(cs_is_stuck(CsOpening{})), Bool.and(Bool.not(cs_is_stuck(CsHeld{})), Bool.and(Bool.not(cs_is_stuck(CsYielding{})), cs_is_stuck(CsStuck{})))))) == True{} : Bool}

def cs_is_stuck_means():
  {==}

# promise: `cs_ev_is_grant` holds for the event CsEvGranted and for nothing else.
# harm: a wider or narrower predicate quietly weakens every law stated with it.
# catches: `cs_ev_is_grant` true for every constructor
law cs_ev_is_grant_means:
  {Bool.and(Bool.not(cs_ev_is_grant(CsEvWant{})), Bool.and(cs_ev_is_grant(CsEvGranted{}), Bool.and(Bool.not(cs_ev_is_grant(CsEvRefused{})), Bool.and(Bool.not(cs_ev_is_grant(CsEvCancel{})), Bool.and(Bool.not(cs_ev_is_grant(CsEvLoaded{})), Bool.and(Bool.not(cs_ev_is_grant(CsEvLoadFailed{})), Bool.and(Bool.not(cs_ev_is_grant(CsEvYield{})), Bool.and(Bool.not(cs_ev_is_grant(CsEvReleased{})), Bool.and(Bool.not(cs_ev_is_grant(CsEvReleaseStuck{})), Bool.and(Bool.not(cs_ev_is_grant(CsEvRecheck{})), Bool.not(cs_ev_is_grant(CsEvReopen{})))))))))))) == True{} : Bool}

def cs_ev_is_grant_means():
  {==}

# promise: `cs_ev_is_reopen` holds for the event CsEvReopen and for nothing else.
# harm: a wider or narrower predicate quietly weakens every law stated with it.
# catches: `cs_ev_is_reopen` true for every constructor
law cs_ev_is_reopen_means:
  {Bool.and(Bool.not(cs_ev_is_reopen(CsEvWant{})), Bool.and(Bool.not(cs_ev_is_reopen(CsEvGranted{})), Bool.and(Bool.not(cs_ev_is_reopen(CsEvRefused{})), Bool.and(Bool.not(cs_ev_is_reopen(CsEvCancel{})), Bool.and(Bool.not(cs_ev_is_reopen(CsEvLoaded{})), Bool.and(Bool.not(cs_ev_is_reopen(CsEvLoadFailed{})), Bool.and(Bool.not(cs_ev_is_reopen(CsEvYield{})), Bool.and(Bool.not(cs_ev_is_reopen(CsEvReleased{})), Bool.and(Bool.not(cs_ev_is_reopen(CsEvReleaseStuck{})), Bool.and(Bool.not(cs_ev_is_reopen(CsEvRecheck{})), cs_ev_is_reopen(CsEvReopen{}))))))))))) == True{} : Bool}

def cs_ev_is_reopen_means():
  {==}

# promise: `cs_ev_is_released` holds for the event CsEvReleased and for nothing else.
# harm: a wider or narrower predicate quietly weakens every law stated with it.
# catches: `cs_ev_is_released` true for every constructor
law cs_ev_is_released_means:
  {Bool.and(Bool.not(cs_ev_is_released(CsEvWant{})), Bool.and(Bool.not(cs_ev_is_released(CsEvGranted{})), Bool.and(Bool.not(cs_ev_is_released(CsEvRefused{})), Bool.and(Bool.not(cs_ev_is_released(CsEvCancel{})), Bool.and(Bool.not(cs_ev_is_released(CsEvLoaded{})), Bool.and(Bool.not(cs_ev_is_released(CsEvLoadFailed{})), Bool.and(Bool.not(cs_ev_is_released(CsEvYield{})), Bool.and(cs_ev_is_released(CsEvReleased{}), Bool.and(Bool.not(cs_ev_is_released(CsEvReleaseStuck{})), Bool.and(Bool.not(cs_ev_is_released(CsEvRecheck{})), Bool.not(cs_ev_is_released(CsEvReopen{})))))))))))) == True{} : Bool}

def cs_ev_is_released_means():
  {==}

# promise: `cs_ev_is_want` holds for the event CsEvWant and for nothing else.
# harm: a wider or narrower predicate quietly weakens every law stated with it.
# catches: `cs_ev_is_want` true for every constructor
law cs_ev_is_want_means:
  {Bool.and(cs_ev_is_want(CsEvWant{}), Bool.and(Bool.not(cs_ev_is_want(CsEvGranted{})), Bool.and(Bool.not(cs_ev_is_want(CsEvRefused{})), Bool.and(Bool.not(cs_ev_is_want(CsEvCancel{})), Bool.and(Bool.not(cs_ev_is_want(CsEvLoaded{})), Bool.and(Bool.not(cs_ev_is_want(CsEvLoadFailed{})), Bool.and(Bool.not(cs_ev_is_want(CsEvYield{})), Bool.and(Bool.not(cs_ev_is_want(CsEvReleased{})), Bool.and(Bool.not(cs_ev_is_want(CsEvReleaseStuck{})), Bool.and(Bool.not(cs_ev_is_want(CsEvRecheck{})), Bool.not(cs_ev_is_want(CsEvReopen{})))))))))))) == True{} : Bool}

def cs_ev_is_want_means():
  {==}

# promise: `cs_ev_is_loaded` holds for the event CsEvLoaded and for nothing else.
# harm: a wider or narrower predicate quietly weakens every law stated with it.
# catches: `cs_ev_is_loaded` true for every constructor
law cs_ev_is_loaded_means:
  {Bool.and(Bool.not(cs_ev_is_loaded(CsEvWant{})), Bool.and(Bool.not(cs_ev_is_loaded(CsEvGranted{})), Bool.and(Bool.not(cs_ev_is_loaded(CsEvRefused{})), Bool.and(Bool.not(cs_ev_is_loaded(CsEvCancel{})), Bool.and(cs_ev_is_loaded(CsEvLoaded{}), Bool.and(Bool.not(cs_ev_is_loaded(CsEvLoadFailed{})), Bool.and(Bool.not(cs_ev_is_loaded(CsEvYield{})), Bool.and(Bool.not(cs_ev_is_loaded(CsEvReleased{})), Bool.and(Bool.not(cs_ev_is_loaded(CsEvReleaseStuck{})), Bool.and(Bool.not(cs_ev_is_loaded(CsEvRecheck{})), Bool.not(cs_ev_is_loaded(CsEvReopen{})))))))))))) == True{} : Bool}

def cs_ev_is_loaded_means():
  {==}

# promise: `cs_ev_is_recheck` holds for the event CsEvRecheck and for nothing else.
# harm: a wider or narrower predicate quietly weakens every law stated with it.
# catches: `cs_ev_is_recheck` true for every constructor
law cs_ev_is_recheck_means:
  {Bool.and(Bool.not(cs_ev_is_recheck(CsEvWant{})), Bool.and(Bool.not(cs_ev_is_recheck(CsEvGranted{})), Bool.and(Bool.not(cs_ev_is_recheck(CsEvRefused{})), Bool.and(Bool.not(cs_ev_is_recheck(CsEvCancel{})), Bool.and(Bool.not(cs_ev_is_recheck(CsEvLoaded{})), Bool.and(Bool.not(cs_ev_is_recheck(CsEvLoadFailed{})), Bool.and(Bool.not(cs_ev_is_recheck(CsEvYield{})), Bool.and(Bool.not(cs_ev_is_recheck(CsEvReleased{})), Bool.and(Bool.not(cs_ev_is_recheck(CsEvReleaseStuck{})), Bool.and(cs_ev_is_recheck(CsEvRecheck{}), Bool.not(cs_ev_is_recheck(CsEvReopen{})))))))))))) == True{} : Bool}

def cs_ev_is_recheck_means():
  {==}

# promise: `cs_ev_is_release_stuck` holds for the event CsEvReleaseStuck and for nothing else.
# harm: a wider or narrower predicate quietly weakens every law stated with it.
# catches: `cs_ev_is_release_stuck` true for every constructor
law cs_ev_is_release_stuck_means:
  {Bool.and(Bool.not(cs_ev_is_release_stuck(CsEvWant{})), Bool.and(Bool.not(cs_ev_is_release_stuck(CsEvGranted{})), Bool.and(Bool.not(cs_ev_is_release_stuck(CsEvRefused{})), Bool.and(Bool.not(cs_ev_is_release_stuck(CsEvCancel{})), Bool.and(Bool.not(cs_ev_is_release_stuck(CsEvLoaded{})), Bool.and(Bool.not(cs_ev_is_release_stuck(CsEvLoadFailed{})), Bool.and(Bool.not(cs_ev_is_release_stuck(CsEvYield{})), Bool.and(Bool.not(cs_ev_is_release_stuck(CsEvReleased{})), Bool.and(cs_ev_is_release_stuck(CsEvReleaseStuck{}), Bool.and(Bool.not(cs_ev_is_release_stuck(CsEvRecheck{})), Bool.not(cs_ev_is_release_stuck(CsEvReopen{})))))))))))) == True{} : Bool}

def cs_ev_is_release_stuck_means():
  {==}

# promise: `cs_ev_ends_ticket` holds for the events CsEvGranted, CsEvCancel, CsEvRefused and for nothing else.
# harm: a wider or narrower predicate quietly weakens every law stated with it.
# catches: `cs_ev_ends_ticket` true for every constructor
law cs_ev_ends_ticket_means:
  {Bool.and(Bool.not(cs_ev_ends_ticket(CsEvWant{})), Bool.and(cs_ev_ends_ticket(CsEvGranted{}), Bool.and(cs_ev_ends_ticket(CsEvRefused{}), Bool.and(cs_ev_ends_ticket(CsEvCancel{}), Bool.and(Bool.not(cs_ev_ends_ticket(CsEvLoaded{})), Bool.and(Bool.not(cs_ev_ends_ticket(CsEvLoadFailed{})), Bool.and(Bool.not(cs_ev_ends_ticket(CsEvYield{})), Bool.and(Bool.not(cs_ev_ends_ticket(CsEvReleased{})), Bool.and(Bool.not(cs_ev_ends_ticket(CsEvReleaseStuck{})), Bool.and(Bool.not(cs_ev_ends_ticket(CsEvRecheck{})), Bool.not(cs_ev_ends_ticket(CsEvReopen{})))))))))))) == True{} : Bool}

def cs_ev_ends_ticket_means():
  {==}

# promise: `cs_ev_ends_use` holds for the events CsEvLoadFailed, CsEvYield and for nothing else.
# harm: a wider or narrower predicate quietly weakens every law stated with it.
# catches: `cs_ev_ends_use` true for every constructor
law cs_ev_ends_use_means:
  {Bool.and(Bool.not(cs_ev_ends_use(CsEvWant{})), Bool.and(Bool.not(cs_ev_ends_use(CsEvGranted{})), Bool.and(Bool.not(cs_ev_ends_use(CsEvRefused{})), Bool.and(Bool.not(cs_ev_ends_use(CsEvCancel{})), Bool.and(Bool.not(cs_ev_ends_use(CsEvLoaded{})), Bool.and(cs_ev_ends_use(CsEvLoadFailed{}), Bool.and(cs_ev_ends_use(CsEvYield{}), Bool.and(Bool.not(cs_ev_ends_use(CsEvReleased{})), Bool.and(Bool.not(cs_ev_ends_use(CsEvReleaseStuck{})), Bool.and(Bool.not(cs_ev_ends_use(CsEvRecheck{})), Bool.not(cs_ev_ends_use(CsEvReopen{})))))))))))) == True{} : Bool}

def cs_ev_ends_use_means():
  {==}

# promise: `cs_ev_ends_load` holds for the events CsEvLoaded, CsEvLoadFailed and for nothing else.
# harm: a wider or narrower predicate quietly weakens every law stated with it.
# catches: `cs_ev_ends_load` true for every constructor
law cs_ev_ends_load_means:
  {Bool.and(Bool.not(cs_ev_ends_load(CsEvWant{})), Bool.and(Bool.not(cs_ev_ends_load(CsEvGranted{})), Bool.and(Bool.not(cs_ev_ends_load(CsEvRefused{})), Bool.and(Bool.not(cs_ev_ends_load(CsEvCancel{})), Bool.and(cs_ev_ends_load(CsEvLoaded{}), Bool.and(cs_ev_ends_load(CsEvLoadFailed{}), Bool.and(Bool.not(cs_ev_ends_load(CsEvYield{})), Bool.and(Bool.not(cs_ev_ends_load(CsEvReleased{})), Bool.and(Bool.not(cs_ev_ends_load(CsEvReleaseStuck{})), Bool.and(Bool.not(cs_ev_ends_load(CsEvRecheck{})), Bool.not(cs_ev_ends_load(CsEvReopen{})))))))))))) == True{} : Bool}

def cs_ev_ends_load_means():
  {==}

# promise: `cs_ev_ends_held` holds for the events CsEvYield, CsEvReopen and for nothing else.
# harm: a wider or narrower predicate quietly weakens every law stated with it.
# catches: `cs_ev_ends_held` true for every constructor
law cs_ev_ends_held_means:
  {Bool.and(Bool.not(cs_ev_ends_held(CsEvWant{})), Bool.and(Bool.not(cs_ev_ends_held(CsEvGranted{})), Bool.and(Bool.not(cs_ev_ends_held(CsEvRefused{})), Bool.and(Bool.not(cs_ev_ends_held(CsEvCancel{})), Bool.and(Bool.not(cs_ev_ends_held(CsEvLoaded{})), Bool.and(Bool.not(cs_ev_ends_held(CsEvLoadFailed{})), Bool.and(cs_ev_ends_held(CsEvYield{}), Bool.and(Bool.not(cs_ev_ends_held(CsEvReleased{})), Bool.and(Bool.not(cs_ev_ends_held(CsEvReleaseStuck{})), Bool.and(Bool.not(cs_ev_ends_held(CsEvRecheck{})), cs_ev_ends_held(CsEvReopen{}))))))))))) == True{} : Bool}

def cs_ev_ends_held_means():
  {==}

# promise: `cs_is_release` holds for the action CsRelease and for nothing else.
# harm: a wider or narrower predicate quietly weakens every law stated with it.
# catches: `cs_is_release` true for every constructor
law cs_is_release_means:
  {Bool.and(Bool.not(cs_is_release(CsKeep{})), cs_is_release(CsRelease{})) == True{} : Bool}

def cs_is_release_means():
  {==}

# promise: a load in progress ends only when the engine is loaded or the load has failed.
# harm: a load cut off by an idle rule drops an engine that is opening the device.
# catches: CsOpening + CsEvYield goes to CsYielding
law cs_load_ends_only_by_result:
  for +s: CsState
  for +ev: CsEvent
  {Bool.and(Bool.and(cs_is_opening(s), Bool.not(cs_is_opening(cs_step(s, ev)))), Bool.not(cs_ev_ends_load(ev))) == False{} : Bool}

def cs_load_ends_only_by_result(s, ev):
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

# promise: a loaded engine's hold ends only when the engine is given up or another model is loaded.
# harm: an event about something else drops a loaded engine.
# catches: CsHeld + CsEvLoadFailed goes to CsYielding
law cs_held_ends_only_by_release:
  for +s: CsState
  for +ev: CsEvent
  {Bool.and(Bool.and(cs_is_held(s), Bool.not(cs_is_held(cs_step(s, ev)))), Bool.not(cs_ev_ends_held(ev))) == False{} : Bool}

def cs_held_ends_only_by_release(s, ev):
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

# promise: a device with a compute context on it, or one still being released, never counts as free.
# harm: an engine opened beside another job's context crashes both.
# catches: the context being released ignored
law cs_busy_device_not_free:
  for active: Bool
  for in_release: Bool
  {Bool.and(cs_device_free(active, in_release), Bool.or(active, in_release)) == False{} : Bool}

def cs_busy_device_not_free(active, in_release):
  match active in_release:
    case True{} True{}: {==}
    case True{} False{}: {==}
    case False{} True{}: {==}
    case False{} False{}: {==}

# promise: a device without a context counts as free.
# harm: a check that never passes keeps the card from everybody.
# catches: no device ever counted as free
law cs_clear_device_is_free:
  {cs_device_free(False{}, False{}) == True{} : Bool}

def cs_clear_device_is_free():
  {==}

# promise: the engine loads only in the state that may open the device.
# harm: an engine opened without the grant can start beside another job.
# catches: the turn not asked
law cs_load_only_on_turn:
  for +s: CsState
  for +parked: Bool
  for +stopping: Bool
  for +lost: Bool
  for +active: Bool
  for +in_release: Bool
  {Bool.and(cs_may_load(s, parked, stopping, lost, active, in_release), Bool.not(cs_may_open(s))) == False{} : Bool}

def cs_load_only_on_turn(s, parked, stopping, lost, active, in_release):
  match s parked stopping lost active in_release:
    case CsOff{} True{} True{} True{} True{} True{}: {==}
    case CsOff{} True{} True{} True{} True{} False{}: {==}
    case CsOff{} True{} True{} True{} False{} True{}: {==}
    case CsOff{} True{} True{} True{} False{} False{}: {==}
    case CsOff{} True{} True{} False{} True{} True{}: {==}
    case CsOff{} True{} True{} False{} True{} False{}: {==}
    case CsOff{} True{} True{} False{} False{} True{}: {==}
    case CsOff{} True{} True{} False{} False{} False{}: {==}
    case CsOff{} True{} False{} True{} True{} True{}: {==}
    case CsOff{} True{} False{} True{} True{} False{}: {==}
    case CsOff{} True{} False{} True{} False{} True{}: {==}
    case CsOff{} True{} False{} True{} False{} False{}: {==}
    case CsOff{} True{} False{} False{} True{} True{}: {==}
    case CsOff{} True{} False{} False{} True{} False{}: {==}
    case CsOff{} True{} False{} False{} False{} True{}: {==}
    case CsOff{} True{} False{} False{} False{} False{}: {==}
    case CsOff{} False{} True{} True{} True{} True{}: {==}
    case CsOff{} False{} True{} True{} True{} False{}: {==}
    case CsOff{} False{} True{} True{} False{} True{}: {==}
    case CsOff{} False{} True{} True{} False{} False{}: {==}
    case CsOff{} False{} True{} False{} True{} True{}: {==}
    case CsOff{} False{} True{} False{} True{} False{}: {==}
    case CsOff{} False{} True{} False{} False{} True{}: {==}
    case CsOff{} False{} True{} False{} False{} False{}: {==}
    case CsOff{} False{} False{} True{} True{} True{}: {==}
    case CsOff{} False{} False{} True{} True{} False{}: {==}
    case CsOff{} False{} False{} True{} False{} True{}: {==}
    case CsOff{} False{} False{} True{} False{} False{}: {==}
    case CsOff{} False{} False{} False{} True{} True{}: {==}
    case CsOff{} False{} False{} False{} True{} False{}: {==}
    case CsOff{} False{} False{} False{} False{} True{}: {==}
    case CsOff{} False{} False{} False{} False{} False{}: {==}
    case CsQueued{} True{} True{} True{} True{} True{}: {==}
    case CsQueued{} True{} True{} True{} True{} False{}: {==}
    case CsQueued{} True{} True{} True{} False{} True{}: {==}
    case CsQueued{} True{} True{} True{} False{} False{}: {==}
    case CsQueued{} True{} True{} False{} True{} True{}: {==}
    case CsQueued{} True{} True{} False{} True{} False{}: {==}
    case CsQueued{} True{} True{} False{} False{} True{}: {==}
    case CsQueued{} True{} True{} False{} False{} False{}: {==}
    case CsQueued{} True{} False{} True{} True{} True{}: {==}
    case CsQueued{} True{} False{} True{} True{} False{}: {==}
    case CsQueued{} True{} False{} True{} False{} True{}: {==}
    case CsQueued{} True{} False{} True{} False{} False{}: {==}
    case CsQueued{} True{} False{} False{} True{} True{}: {==}
    case CsQueued{} True{} False{} False{} True{} False{}: {==}
    case CsQueued{} True{} False{} False{} False{} True{}: {==}
    case CsQueued{} True{} False{} False{} False{} False{}: {==}
    case CsQueued{} False{} True{} True{} True{} True{}: {==}
    case CsQueued{} False{} True{} True{} True{} False{}: {==}
    case CsQueued{} False{} True{} True{} False{} True{}: {==}
    case CsQueued{} False{} True{} True{} False{} False{}: {==}
    case CsQueued{} False{} True{} False{} True{} True{}: {==}
    case CsQueued{} False{} True{} False{} True{} False{}: {==}
    case CsQueued{} False{} True{} False{} False{} True{}: {==}
    case CsQueued{} False{} True{} False{} False{} False{}: {==}
    case CsQueued{} False{} False{} True{} True{} True{}: {==}
    case CsQueued{} False{} False{} True{} True{} False{}: {==}
    case CsQueued{} False{} False{} True{} False{} True{}: {==}
    case CsQueued{} False{} False{} True{} False{} False{}: {==}
    case CsQueued{} False{} False{} False{} True{} True{}: {==}
    case CsQueued{} False{} False{} False{} True{} False{}: {==}
    case CsQueued{} False{} False{} False{} False{} True{}: {==}
    case CsQueued{} False{} False{} False{} False{} False{}: {==}
    case CsOpening{} True{} True{} True{} True{} True{}: {==}
    case CsOpening{} True{} True{} True{} True{} False{}: {==}
    case CsOpening{} True{} True{} True{} False{} True{}: {==}
    case CsOpening{} True{} True{} True{} False{} False{}: {==}
    case CsOpening{} True{} True{} False{} True{} True{}: {==}
    case CsOpening{} True{} True{} False{} True{} False{}: {==}
    case CsOpening{} True{} True{} False{} False{} True{}: {==}
    case CsOpening{} True{} True{} False{} False{} False{}: {==}
    case CsOpening{} True{} False{} True{} True{} True{}: {==}
    case CsOpening{} True{} False{} True{} True{} False{}: {==}
    case CsOpening{} True{} False{} True{} False{} True{}: {==}
    case CsOpening{} True{} False{} True{} False{} False{}: {==}
    case CsOpening{} True{} False{} False{} True{} True{}: {==}
    case CsOpening{} True{} False{} False{} True{} False{}: {==}
    case CsOpening{} True{} False{} False{} False{} True{}: {==}
    case CsOpening{} True{} False{} False{} False{} False{}: {==}
    case CsOpening{} False{} True{} True{} True{} True{}: {==}
    case CsOpening{} False{} True{} True{} True{} False{}: {==}
    case CsOpening{} False{} True{} True{} False{} True{}: {==}
    case CsOpening{} False{} True{} True{} False{} False{}: {==}
    case CsOpening{} False{} True{} False{} True{} True{}: {==}
    case CsOpening{} False{} True{} False{} True{} False{}: {==}
    case CsOpening{} False{} True{} False{} False{} True{}: {==}
    case CsOpening{} False{} True{} False{} False{} False{}: {==}
    case CsOpening{} False{} False{} True{} True{} True{}: {==}
    case CsOpening{} False{} False{} True{} True{} False{}: {==}
    case CsOpening{} False{} False{} True{} False{} True{}: {==}
    case CsOpening{} False{} False{} True{} False{} False{}: {==}
    case CsOpening{} False{} False{} False{} True{} True{}: {==}
    case CsOpening{} False{} False{} False{} True{} False{}: {==}
    case CsOpening{} False{} False{} False{} False{} True{}: {==}
    case CsOpening{} False{} False{} False{} False{} False{}: {==}
    case CsHeld{} True{} True{} True{} True{} True{}: {==}
    case CsHeld{} True{} True{} True{} True{} False{}: {==}
    case CsHeld{} True{} True{} True{} False{} True{}: {==}
    case CsHeld{} True{} True{} True{} False{} False{}: {==}
    case CsHeld{} True{} True{} False{} True{} True{}: {==}
    case CsHeld{} True{} True{} False{} True{} False{}: {==}
    case CsHeld{} True{} True{} False{} False{} True{}: {==}
    case CsHeld{} True{} True{} False{} False{} False{}: {==}
    case CsHeld{} True{} False{} True{} True{} True{}: {==}
    case CsHeld{} True{} False{} True{} True{} False{}: {==}
    case CsHeld{} True{} False{} True{} False{} True{}: {==}
    case CsHeld{} True{} False{} True{} False{} False{}: {==}
    case CsHeld{} True{} False{} False{} True{} True{}: {==}
    case CsHeld{} True{} False{} False{} True{} False{}: {==}
    case CsHeld{} True{} False{} False{} False{} True{}: {==}
    case CsHeld{} True{} False{} False{} False{} False{}: {==}
    case CsHeld{} False{} True{} True{} True{} True{}: {==}
    case CsHeld{} False{} True{} True{} True{} False{}: {==}
    case CsHeld{} False{} True{} True{} False{} True{}: {==}
    case CsHeld{} False{} True{} True{} False{} False{}: {==}
    case CsHeld{} False{} True{} False{} True{} True{}: {==}
    case CsHeld{} False{} True{} False{} True{} False{}: {==}
    case CsHeld{} False{} True{} False{} False{} True{}: {==}
    case CsHeld{} False{} True{} False{} False{} False{}: {==}
    case CsHeld{} False{} False{} True{} True{} True{}: {==}
    case CsHeld{} False{} False{} True{} True{} False{}: {==}
    case CsHeld{} False{} False{} True{} False{} True{}: {==}
    case CsHeld{} False{} False{} True{} False{} False{}: {==}
    case CsHeld{} False{} False{} False{} True{} True{}: {==}
    case CsHeld{} False{} False{} False{} True{} False{}: {==}
    case CsHeld{} False{} False{} False{} False{} True{}: {==}
    case CsHeld{} False{} False{} False{} False{} False{}: {==}
    case CsYielding{} True{} True{} True{} True{} True{}: {==}
    case CsYielding{} True{} True{} True{} True{} False{}: {==}
    case CsYielding{} True{} True{} True{} False{} True{}: {==}
    case CsYielding{} True{} True{} True{} False{} False{}: {==}
    case CsYielding{} True{} True{} False{} True{} True{}: {==}
    case CsYielding{} True{} True{} False{} True{} False{}: {==}
    case CsYielding{} True{} True{} False{} False{} True{}: {==}
    case CsYielding{} True{} True{} False{} False{} False{}: {==}
    case CsYielding{} True{} False{} True{} True{} True{}: {==}
    case CsYielding{} True{} False{} True{} True{} False{}: {==}
    case CsYielding{} True{} False{} True{} False{} True{}: {==}
    case CsYielding{} True{} False{} True{} False{} False{}: {==}
    case CsYielding{} True{} False{} False{} True{} True{}: {==}
    case CsYielding{} True{} False{} False{} True{} False{}: {==}
    case CsYielding{} True{} False{} False{} False{} True{}: {==}
    case CsYielding{} True{} False{} False{} False{} False{}: {==}
    case CsYielding{} False{} True{} True{} True{} True{}: {==}
    case CsYielding{} False{} True{} True{} True{} False{}: {==}
    case CsYielding{} False{} True{} True{} False{} True{}: {==}
    case CsYielding{} False{} True{} True{} False{} False{}: {==}
    case CsYielding{} False{} True{} False{} True{} True{}: {==}
    case CsYielding{} False{} True{} False{} True{} False{}: {==}
    case CsYielding{} False{} True{} False{} False{} True{}: {==}
    case CsYielding{} False{} True{} False{} False{} False{}: {==}
    case CsYielding{} False{} False{} True{} True{} True{}: {==}
    case CsYielding{} False{} False{} True{} True{} False{}: {==}
    case CsYielding{} False{} False{} True{} False{} True{}: {==}
    case CsYielding{} False{} False{} True{} False{} False{}: {==}
    case CsYielding{} False{} False{} False{} True{} True{}: {==}
    case CsYielding{} False{} False{} False{} True{} False{}: {==}
    case CsYielding{} False{} False{} False{} False{} True{}: {==}
    case CsYielding{} False{} False{} False{} False{} False{}: {==}
    case CsStuck{} True{} True{} True{} True{} True{}: {==}
    case CsStuck{} True{} True{} True{} True{} False{}: {==}
    case CsStuck{} True{} True{} True{} False{} True{}: {==}
    case CsStuck{} True{} True{} True{} False{} False{}: {==}
    case CsStuck{} True{} True{} False{} True{} True{}: {==}
    case CsStuck{} True{} True{} False{} True{} False{}: {==}
    case CsStuck{} True{} True{} False{} False{} True{}: {==}
    case CsStuck{} True{} True{} False{} False{} False{}: {==}
    case CsStuck{} True{} False{} True{} True{} True{}: {==}
    case CsStuck{} True{} False{} True{} True{} False{}: {==}
    case CsStuck{} True{} False{} True{} False{} True{}: {==}
    case CsStuck{} True{} False{} True{} False{} False{}: {==}
    case CsStuck{} True{} False{} False{} True{} True{}: {==}
    case CsStuck{} True{} False{} False{} True{} False{}: {==}
    case CsStuck{} True{} False{} False{} False{} True{}: {==}
    case CsStuck{} True{} False{} False{} False{} False{}: {==}
    case CsStuck{} False{} True{} True{} True{} True{}: {==}
    case CsStuck{} False{} True{} True{} True{} False{}: {==}
    case CsStuck{} False{} True{} True{} False{} True{}: {==}
    case CsStuck{} False{} True{} True{} False{} False{}: {==}
    case CsStuck{} False{} True{} False{} True{} True{}: {==}
    case CsStuck{} False{} True{} False{} True{} False{}: {==}
    case CsStuck{} False{} True{} False{} False{} True{}: {==}
    case CsStuck{} False{} True{} False{} False{} False{}: {==}
    case CsStuck{} False{} False{} True{} True{} True{}: {==}
    case CsStuck{} False{} False{} True{} True{} False{}: {==}
    case CsStuck{} False{} False{} True{} False{} True{}: {==}
    case CsStuck{} False{} False{} True{} False{} False{}: {==}
    case CsStuck{} False{} False{} False{} True{} True{}: {==}
    case CsStuck{} False{} False{} False{} True{} False{}: {==}
    case CsStuck{} False{} False{} False{} False{} True{}: {==}
    case CsStuck{} False{} False{} False{} False{} False{}: {==}

# promise: the engine never loads on a server that is parked or stopping, once its lock is lost, or while the device is not free.
# harm: an engine opened beside another job crashes both.
# catches: a lost lock ignored
law cs_load_needs_lock_and_device:
  for +s: CsState
  for +parked: Bool
  for +stopping: Bool
  for +lost: Bool
  for +active: Bool
  for +in_release: Bool
  {Bool.and(cs_may_load(s, parked, stopping, lost, active, in_release), Bool.or(Bool.or(parked, Bool.or(stopping, lost)), Bool.not(cs_device_free(active, in_release)))) == False{} : Bool}

def cs_load_needs_lock_and_device(s, parked, stopping, lost, active, in_release):
  match s parked stopping lost active in_release:
    case CsOff{} True{} True{} True{} True{} True{}: {==}
    case CsOff{} True{} True{} True{} True{} False{}: {==}
    case CsOff{} True{} True{} True{} False{} True{}: {==}
    case CsOff{} True{} True{} True{} False{} False{}: {==}
    case CsOff{} True{} True{} False{} True{} True{}: {==}
    case CsOff{} True{} True{} False{} True{} False{}: {==}
    case CsOff{} True{} True{} False{} False{} True{}: {==}
    case CsOff{} True{} True{} False{} False{} False{}: {==}
    case CsOff{} True{} False{} True{} True{} True{}: {==}
    case CsOff{} True{} False{} True{} True{} False{}: {==}
    case CsOff{} True{} False{} True{} False{} True{}: {==}
    case CsOff{} True{} False{} True{} False{} False{}: {==}
    case CsOff{} True{} False{} False{} True{} True{}: {==}
    case CsOff{} True{} False{} False{} True{} False{}: {==}
    case CsOff{} True{} False{} False{} False{} True{}: {==}
    case CsOff{} True{} False{} False{} False{} False{}: {==}
    case CsOff{} False{} True{} True{} True{} True{}: {==}
    case CsOff{} False{} True{} True{} True{} False{}: {==}
    case CsOff{} False{} True{} True{} False{} True{}: {==}
    case CsOff{} False{} True{} True{} False{} False{}: {==}
    case CsOff{} False{} True{} False{} True{} True{}: {==}
    case CsOff{} False{} True{} False{} True{} False{}: {==}
    case CsOff{} False{} True{} False{} False{} True{}: {==}
    case CsOff{} False{} True{} False{} False{} False{}: {==}
    case CsOff{} False{} False{} True{} True{} True{}: {==}
    case CsOff{} False{} False{} True{} True{} False{}: {==}
    case CsOff{} False{} False{} True{} False{} True{}: {==}
    case CsOff{} False{} False{} True{} False{} False{}: {==}
    case CsOff{} False{} False{} False{} True{} True{}: {==}
    case CsOff{} False{} False{} False{} True{} False{}: {==}
    case CsOff{} False{} False{} False{} False{} True{}: {==}
    case CsOff{} False{} False{} False{} False{} False{}: {==}
    case CsQueued{} True{} True{} True{} True{} True{}: {==}
    case CsQueued{} True{} True{} True{} True{} False{}: {==}
    case CsQueued{} True{} True{} True{} False{} True{}: {==}
    case CsQueued{} True{} True{} True{} False{} False{}: {==}
    case CsQueued{} True{} True{} False{} True{} True{}: {==}
    case CsQueued{} True{} True{} False{} True{} False{}: {==}
    case CsQueued{} True{} True{} False{} False{} True{}: {==}
    case CsQueued{} True{} True{} False{} False{} False{}: {==}
    case CsQueued{} True{} False{} True{} True{} True{}: {==}
    case CsQueued{} True{} False{} True{} True{} False{}: {==}
    case CsQueued{} True{} False{} True{} False{} True{}: {==}
    case CsQueued{} True{} False{} True{} False{} False{}: {==}
    case CsQueued{} True{} False{} False{} True{} True{}: {==}
    case CsQueued{} True{} False{} False{} True{} False{}: {==}
    case CsQueued{} True{} False{} False{} False{} True{}: {==}
    case CsQueued{} True{} False{} False{} False{} False{}: {==}
    case CsQueued{} False{} True{} True{} True{} True{}: {==}
    case CsQueued{} False{} True{} True{} True{} False{}: {==}
    case CsQueued{} False{} True{} True{} False{} True{}: {==}
    case CsQueued{} False{} True{} True{} False{} False{}: {==}
    case CsQueued{} False{} True{} False{} True{} True{}: {==}
    case CsQueued{} False{} True{} False{} True{} False{}: {==}
    case CsQueued{} False{} True{} False{} False{} True{}: {==}
    case CsQueued{} False{} True{} False{} False{} False{}: {==}
    case CsQueued{} False{} False{} True{} True{} True{}: {==}
    case CsQueued{} False{} False{} True{} True{} False{}: {==}
    case CsQueued{} False{} False{} True{} False{} True{}: {==}
    case CsQueued{} False{} False{} True{} False{} False{}: {==}
    case CsQueued{} False{} False{} False{} True{} True{}: {==}
    case CsQueued{} False{} False{} False{} True{} False{}: {==}
    case CsQueued{} False{} False{} False{} False{} True{}: {==}
    case CsQueued{} False{} False{} False{} False{} False{}: {==}
    case CsOpening{} True{} True{} True{} True{} True{}: {==}
    case CsOpening{} True{} True{} True{} True{} False{}: {==}
    case CsOpening{} True{} True{} True{} False{} True{}: {==}
    case CsOpening{} True{} True{} True{} False{} False{}: {==}
    case CsOpening{} True{} True{} False{} True{} True{}: {==}
    case CsOpening{} True{} True{} False{} True{} False{}: {==}
    case CsOpening{} True{} True{} False{} False{} True{}: {==}
    case CsOpening{} True{} True{} False{} False{} False{}: {==}
    case CsOpening{} True{} False{} True{} True{} True{}: {==}
    case CsOpening{} True{} False{} True{} True{} False{}: {==}
    case CsOpening{} True{} False{} True{} False{} True{}: {==}
    case CsOpening{} True{} False{} True{} False{} False{}: {==}
    case CsOpening{} True{} False{} False{} True{} True{}: {==}
    case CsOpening{} True{} False{} False{} True{} False{}: {==}
    case CsOpening{} True{} False{} False{} False{} True{}: {==}
    case CsOpening{} True{} False{} False{} False{} False{}: {==}
    case CsOpening{} False{} True{} True{} True{} True{}: {==}
    case CsOpening{} False{} True{} True{} True{} False{}: {==}
    case CsOpening{} False{} True{} True{} False{} True{}: {==}
    case CsOpening{} False{} True{} True{} False{} False{}: {==}
    case CsOpening{} False{} True{} False{} True{} True{}: {==}
    case CsOpening{} False{} True{} False{} True{} False{}: {==}
    case CsOpening{} False{} True{} False{} False{} True{}: {==}
    case CsOpening{} False{} True{} False{} False{} False{}: {==}
    case CsOpening{} False{} False{} True{} True{} True{}: {==}
    case CsOpening{} False{} False{} True{} True{} False{}: {==}
    case CsOpening{} False{} False{} True{} False{} True{}: {==}
    case CsOpening{} False{} False{} True{} False{} False{}: {==}
    case CsOpening{} False{} False{} False{} True{} True{}: {==}
    case CsOpening{} False{} False{} False{} True{} False{}: {==}
    case CsOpening{} False{} False{} False{} False{} True{}: {==}
    case CsOpening{} False{} False{} False{} False{} False{}: {==}
    case CsHeld{} True{} True{} True{} True{} True{}: {==}
    case CsHeld{} True{} True{} True{} True{} False{}: {==}
    case CsHeld{} True{} True{} True{} False{} True{}: {==}
    case CsHeld{} True{} True{} True{} False{} False{}: {==}
    case CsHeld{} True{} True{} False{} True{} True{}: {==}
    case CsHeld{} True{} True{} False{} True{} False{}: {==}
    case CsHeld{} True{} True{} False{} False{} True{}: {==}
    case CsHeld{} True{} True{} False{} False{} False{}: {==}
    case CsHeld{} True{} False{} True{} True{} True{}: {==}
    case CsHeld{} True{} False{} True{} True{} False{}: {==}
    case CsHeld{} True{} False{} True{} False{} True{}: {==}
    case CsHeld{} True{} False{} True{} False{} False{}: {==}
    case CsHeld{} True{} False{} False{} True{} True{}: {==}
    case CsHeld{} True{} False{} False{} True{} False{}: {==}
    case CsHeld{} True{} False{} False{} False{} True{}: {==}
    case CsHeld{} True{} False{} False{} False{} False{}: {==}
    case CsHeld{} False{} True{} True{} True{} True{}: {==}
    case CsHeld{} False{} True{} True{} True{} False{}: {==}
    case CsHeld{} False{} True{} True{} False{} True{}: {==}
    case CsHeld{} False{} True{} True{} False{} False{}: {==}
    case CsHeld{} False{} True{} False{} True{} True{}: {==}
    case CsHeld{} False{} True{} False{} True{} False{}: {==}
    case CsHeld{} False{} True{} False{} False{} True{}: {==}
    case CsHeld{} False{} True{} False{} False{} False{}: {==}
    case CsHeld{} False{} False{} True{} True{} True{}: {==}
    case CsHeld{} False{} False{} True{} True{} False{}: {==}
    case CsHeld{} False{} False{} True{} False{} True{}: {==}
    case CsHeld{} False{} False{} True{} False{} False{}: {==}
    case CsHeld{} False{} False{} False{} True{} True{}: {==}
    case CsHeld{} False{} False{} False{} True{} False{}: {==}
    case CsHeld{} False{} False{} False{} False{} True{}: {==}
    case CsHeld{} False{} False{} False{} False{} False{}: {==}
    case CsYielding{} True{} True{} True{} True{} True{}: {==}
    case CsYielding{} True{} True{} True{} True{} False{}: {==}
    case CsYielding{} True{} True{} True{} False{} True{}: {==}
    case CsYielding{} True{} True{} True{} False{} False{}: {==}
    case CsYielding{} True{} True{} False{} True{} True{}: {==}
    case CsYielding{} True{} True{} False{} True{} False{}: {==}
    case CsYielding{} True{} True{} False{} False{} True{}: {==}
    case CsYielding{} True{} True{} False{} False{} False{}: {==}
    case CsYielding{} True{} False{} True{} True{} True{}: {==}
    case CsYielding{} True{} False{} True{} True{} False{}: {==}
    case CsYielding{} True{} False{} True{} False{} True{}: {==}
    case CsYielding{} True{} False{} True{} False{} False{}: {==}
    case CsYielding{} True{} False{} False{} True{} True{}: {==}
    case CsYielding{} True{} False{} False{} True{} False{}: {==}
    case CsYielding{} True{} False{} False{} False{} True{}: {==}
    case CsYielding{} True{} False{} False{} False{} False{}: {==}
    case CsYielding{} False{} True{} True{} True{} True{}: {==}
    case CsYielding{} False{} True{} True{} True{} False{}: {==}
    case CsYielding{} False{} True{} True{} False{} True{}: {==}
    case CsYielding{} False{} True{} True{} False{} False{}: {==}
    case CsYielding{} False{} True{} False{} True{} True{}: {==}
    case CsYielding{} False{} True{} False{} True{} False{}: {==}
    case CsYielding{} False{} True{} False{} False{} True{}: {==}
    case CsYielding{} False{} True{} False{} False{} False{}: {==}
    case CsYielding{} False{} False{} True{} True{} True{}: {==}
    case CsYielding{} False{} False{} True{} True{} False{}: {==}
    case CsYielding{} False{} False{} True{} False{} True{}: {==}
    case CsYielding{} False{} False{} True{} False{} False{}: {==}
    case CsYielding{} False{} False{} False{} True{} True{}: {==}
    case CsYielding{} False{} False{} False{} True{} False{}: {==}
    case CsYielding{} False{} False{} False{} False{} True{}: {==}
    case CsYielding{} False{} False{} False{} False{} False{}: {==}
    case CsStuck{} True{} True{} True{} True{} True{}: {==}
    case CsStuck{} True{} True{} True{} True{} False{}: {==}
    case CsStuck{} True{} True{} True{} False{} True{}: {==}
    case CsStuck{} True{} True{} True{} False{} False{}: {==}
    case CsStuck{} True{} True{} False{} True{} True{}: {==}
    case CsStuck{} True{} True{} False{} True{} False{}: {==}
    case CsStuck{} True{} True{} False{} False{} True{}: {==}
    case CsStuck{} True{} True{} False{} False{} False{}: {==}
    case CsStuck{} True{} False{} True{} True{} True{}: {==}
    case CsStuck{} True{} False{} True{} True{} False{}: {==}
    case CsStuck{} True{} False{} True{} False{} True{}: {==}
    case CsStuck{} True{} False{} True{} False{} False{}: {==}
    case CsStuck{} True{} False{} False{} True{} True{}: {==}
    case CsStuck{} True{} False{} False{} True{} False{}: {==}
    case CsStuck{} True{} False{} False{} False{} True{}: {==}
    case CsStuck{} True{} False{} False{} False{} False{}: {==}
    case CsStuck{} False{} True{} True{} True{} True{}: {==}
    case CsStuck{} False{} True{} True{} True{} False{}: {==}
    case CsStuck{} False{} True{} True{} False{} True{}: {==}
    case CsStuck{} False{} True{} True{} False{} False{}: {==}
    case CsStuck{} False{} True{} False{} True{} True{}: {==}
    case CsStuck{} False{} True{} False{} True{} False{}: {==}
    case CsStuck{} False{} True{} False{} False{} True{}: {==}
    case CsStuck{} False{} True{} False{} False{} False{}: {==}
    case CsStuck{} False{} False{} True{} True{} True{}: {==}
    case CsStuck{} False{} False{} True{} True{} False{}: {==}
    case CsStuck{} False{} False{} True{} False{} True{}: {==}
    case CsStuck{} False{} False{} True{} False{} False{}: {==}
    case CsStuck{} False{} False{} False{} True{} True{}: {==}
    case CsStuck{} False{} False{} False{} True{} False{}: {==}
    case CsStuck{} False{} False{} False{} False{} True{}: {==}
    case CsStuck{} False{} False{} False{} False{} False{}: {==}

# promise: a granted server with its lock and a free device, neither parked nor stopping, may load.
# harm: a server that is never allowed to load keeps the card and answers nobody.
# catches: the device check the wrong way round (a load only onto a busy device)
law cs_granted_server_loads:
  {cs_may_load(CsOpening{}, False{}, False{}, False{}, False{}, False{}) == True{} : Bool}

def cs_granted_server_loads():
  {==}

# promise: another model is loaded without queueing only by a server that holds the card, is neither parked nor stopping, with its lock not lost and the device free.
# harm: a server whose lock was broken reopens the device beside the next job.
# catches: a lost lock ignored
law cs_reopen_needs_lock_and_device:
  for +s: CsState
  for +parked: Bool
  for +stopping: Bool
  for +lost: Bool
  for +active: Bool
  for +in_release: Bool
  {Bool.and(cs_may_reopen(s, parked, stopping, lost, active, in_release), Bool.or(Bool.not(cs_is_held(s)), Bool.or(Bool.or(parked, Bool.or(stopping, lost)), Bool.not(cs_device_free(active, in_release))))) == False{} : Bool}

def cs_reopen_needs_lock_and_device(s, parked, stopping, lost, active, in_release):
  match s parked stopping lost active in_release:
    case CsOff{} True{} True{} True{} True{} True{}: {==}
    case CsOff{} True{} True{} True{} True{} False{}: {==}
    case CsOff{} True{} True{} True{} False{} True{}: {==}
    case CsOff{} True{} True{} True{} False{} False{}: {==}
    case CsOff{} True{} True{} False{} True{} True{}: {==}
    case CsOff{} True{} True{} False{} True{} False{}: {==}
    case CsOff{} True{} True{} False{} False{} True{}: {==}
    case CsOff{} True{} True{} False{} False{} False{}: {==}
    case CsOff{} True{} False{} True{} True{} True{}: {==}
    case CsOff{} True{} False{} True{} True{} False{}: {==}
    case CsOff{} True{} False{} True{} False{} True{}: {==}
    case CsOff{} True{} False{} True{} False{} False{}: {==}
    case CsOff{} True{} False{} False{} True{} True{}: {==}
    case CsOff{} True{} False{} False{} True{} False{}: {==}
    case CsOff{} True{} False{} False{} False{} True{}: {==}
    case CsOff{} True{} False{} False{} False{} False{}: {==}
    case CsOff{} False{} True{} True{} True{} True{}: {==}
    case CsOff{} False{} True{} True{} True{} False{}: {==}
    case CsOff{} False{} True{} True{} False{} True{}: {==}
    case CsOff{} False{} True{} True{} False{} False{}: {==}
    case CsOff{} False{} True{} False{} True{} True{}: {==}
    case CsOff{} False{} True{} False{} True{} False{}: {==}
    case CsOff{} False{} True{} False{} False{} True{}: {==}
    case CsOff{} False{} True{} False{} False{} False{}: {==}
    case CsOff{} False{} False{} True{} True{} True{}: {==}
    case CsOff{} False{} False{} True{} True{} False{}: {==}
    case CsOff{} False{} False{} True{} False{} True{}: {==}
    case CsOff{} False{} False{} True{} False{} False{}: {==}
    case CsOff{} False{} False{} False{} True{} True{}: {==}
    case CsOff{} False{} False{} False{} True{} False{}: {==}
    case CsOff{} False{} False{} False{} False{} True{}: {==}
    case CsOff{} False{} False{} False{} False{} False{}: {==}
    case CsQueued{} True{} True{} True{} True{} True{}: {==}
    case CsQueued{} True{} True{} True{} True{} False{}: {==}
    case CsQueued{} True{} True{} True{} False{} True{}: {==}
    case CsQueued{} True{} True{} True{} False{} False{}: {==}
    case CsQueued{} True{} True{} False{} True{} True{}: {==}
    case CsQueued{} True{} True{} False{} True{} False{}: {==}
    case CsQueued{} True{} True{} False{} False{} True{}: {==}
    case CsQueued{} True{} True{} False{} False{} False{}: {==}
    case CsQueued{} True{} False{} True{} True{} True{}: {==}
    case CsQueued{} True{} False{} True{} True{} False{}: {==}
    case CsQueued{} True{} False{} True{} False{} True{}: {==}
    case CsQueued{} True{} False{} True{} False{} False{}: {==}
    case CsQueued{} True{} False{} False{} True{} True{}: {==}
    case CsQueued{} True{} False{} False{} True{} False{}: {==}
    case CsQueued{} True{} False{} False{} False{} True{}: {==}
    case CsQueued{} True{} False{} False{} False{} False{}: {==}
    case CsQueued{} False{} True{} True{} True{} True{}: {==}
    case CsQueued{} False{} True{} True{} True{} False{}: {==}
    case CsQueued{} False{} True{} True{} False{} True{}: {==}
    case CsQueued{} False{} True{} True{} False{} False{}: {==}
    case CsQueued{} False{} True{} False{} True{} True{}: {==}
    case CsQueued{} False{} True{} False{} True{} False{}: {==}
    case CsQueued{} False{} True{} False{} False{} True{}: {==}
    case CsQueued{} False{} True{} False{} False{} False{}: {==}
    case CsQueued{} False{} False{} True{} True{} True{}: {==}
    case CsQueued{} False{} False{} True{} True{} False{}: {==}
    case CsQueued{} False{} False{} True{} False{} True{}: {==}
    case CsQueued{} False{} False{} True{} False{} False{}: {==}
    case CsQueued{} False{} False{} False{} True{} True{}: {==}
    case CsQueued{} False{} False{} False{} True{} False{}: {==}
    case CsQueued{} False{} False{} False{} False{} True{}: {==}
    case CsQueued{} False{} False{} False{} False{} False{}: {==}
    case CsOpening{} True{} True{} True{} True{} True{}: {==}
    case CsOpening{} True{} True{} True{} True{} False{}: {==}
    case CsOpening{} True{} True{} True{} False{} True{}: {==}
    case CsOpening{} True{} True{} True{} False{} False{}: {==}
    case CsOpening{} True{} True{} False{} True{} True{}: {==}
    case CsOpening{} True{} True{} False{} True{} False{}: {==}
    case CsOpening{} True{} True{} False{} False{} True{}: {==}
    case CsOpening{} True{} True{} False{} False{} False{}: {==}
    case CsOpening{} True{} False{} True{} True{} True{}: {==}
    case CsOpening{} True{} False{} True{} True{} False{}: {==}
    case CsOpening{} True{} False{} True{} False{} True{}: {==}
    case CsOpening{} True{} False{} True{} False{} False{}: {==}
    case CsOpening{} True{} False{} False{} True{} True{}: {==}
    case CsOpening{} True{} False{} False{} True{} False{}: {==}
    case CsOpening{} True{} False{} False{} False{} True{}: {==}
    case CsOpening{} True{} False{} False{} False{} False{}: {==}
    case CsOpening{} False{} True{} True{} True{} True{}: {==}
    case CsOpening{} False{} True{} True{} True{} False{}: {==}
    case CsOpening{} False{} True{} True{} False{} True{}: {==}
    case CsOpening{} False{} True{} True{} False{} False{}: {==}
    case CsOpening{} False{} True{} False{} True{} True{}: {==}
    case CsOpening{} False{} True{} False{} True{} False{}: {==}
    case CsOpening{} False{} True{} False{} False{} True{}: {==}
    case CsOpening{} False{} True{} False{} False{} False{}: {==}
    case CsOpening{} False{} False{} True{} True{} True{}: {==}
    case CsOpening{} False{} False{} True{} True{} False{}: {==}
    case CsOpening{} False{} False{} True{} False{} True{}: {==}
    case CsOpening{} False{} False{} True{} False{} False{}: {==}
    case CsOpening{} False{} False{} False{} True{} True{}: {==}
    case CsOpening{} False{} False{} False{} True{} False{}: {==}
    case CsOpening{} False{} False{} False{} False{} True{}: {==}
    case CsOpening{} False{} False{} False{} False{} False{}: {==}
    case CsHeld{} True{} True{} True{} True{} True{}: {==}
    case CsHeld{} True{} True{} True{} True{} False{}: {==}
    case CsHeld{} True{} True{} True{} False{} True{}: {==}
    case CsHeld{} True{} True{} True{} False{} False{}: {==}
    case CsHeld{} True{} True{} False{} True{} True{}: {==}
    case CsHeld{} True{} True{} False{} True{} False{}: {==}
    case CsHeld{} True{} True{} False{} False{} True{}: {==}
    case CsHeld{} True{} True{} False{} False{} False{}: {==}
    case CsHeld{} True{} False{} True{} True{} True{}: {==}
    case CsHeld{} True{} False{} True{} True{} False{}: {==}
    case CsHeld{} True{} False{} True{} False{} True{}: {==}
    case CsHeld{} True{} False{} True{} False{} False{}: {==}
    case CsHeld{} True{} False{} False{} True{} True{}: {==}
    case CsHeld{} True{} False{} False{} True{} False{}: {==}
    case CsHeld{} True{} False{} False{} False{} True{}: {==}
    case CsHeld{} True{} False{} False{} False{} False{}: {==}
    case CsHeld{} False{} True{} True{} True{} True{}: {==}
    case CsHeld{} False{} True{} True{} True{} False{}: {==}
    case CsHeld{} False{} True{} True{} False{} True{}: {==}
    case CsHeld{} False{} True{} True{} False{} False{}: {==}
    case CsHeld{} False{} True{} False{} True{} True{}: {==}
    case CsHeld{} False{} True{} False{} True{} False{}: {==}
    case CsHeld{} False{} True{} False{} False{} True{}: {==}
    case CsHeld{} False{} True{} False{} False{} False{}: {==}
    case CsHeld{} False{} False{} True{} True{} True{}: {==}
    case CsHeld{} False{} False{} True{} True{} False{}: {==}
    case CsHeld{} False{} False{} True{} False{} True{}: {==}
    case CsHeld{} False{} False{} True{} False{} False{}: {==}
    case CsHeld{} False{} False{} False{} True{} True{}: {==}
    case CsHeld{} False{} False{} False{} True{} False{}: {==}
    case CsHeld{} False{} False{} False{} False{} True{}: {==}
    case CsHeld{} False{} False{} False{} False{} False{}: {==}
    case CsYielding{} True{} True{} True{} True{} True{}: {==}
    case CsYielding{} True{} True{} True{} True{} False{}: {==}
    case CsYielding{} True{} True{} True{} False{} True{}: {==}
    case CsYielding{} True{} True{} True{} False{} False{}: {==}
    case CsYielding{} True{} True{} False{} True{} True{}: {==}
    case CsYielding{} True{} True{} False{} True{} False{}: {==}
    case CsYielding{} True{} True{} False{} False{} True{}: {==}
    case CsYielding{} True{} True{} False{} False{} False{}: {==}
    case CsYielding{} True{} False{} True{} True{} True{}: {==}
    case CsYielding{} True{} False{} True{} True{} False{}: {==}
    case CsYielding{} True{} False{} True{} False{} True{}: {==}
    case CsYielding{} True{} False{} True{} False{} False{}: {==}
    case CsYielding{} True{} False{} False{} True{} True{}: {==}
    case CsYielding{} True{} False{} False{} True{} False{}: {==}
    case CsYielding{} True{} False{} False{} False{} True{}: {==}
    case CsYielding{} True{} False{} False{} False{} False{}: {==}
    case CsYielding{} False{} True{} True{} True{} True{}: {==}
    case CsYielding{} False{} True{} True{} True{} False{}: {==}
    case CsYielding{} False{} True{} True{} False{} True{}: {==}
    case CsYielding{} False{} True{} True{} False{} False{}: {==}
    case CsYielding{} False{} True{} False{} True{} True{}: {==}
    case CsYielding{} False{} True{} False{} True{} False{}: {==}
    case CsYielding{} False{} True{} False{} False{} True{}: {==}
    case CsYielding{} False{} True{} False{} False{} False{}: {==}
    case CsYielding{} False{} False{} True{} True{} True{}: {==}
    case CsYielding{} False{} False{} True{} True{} False{}: {==}
    case CsYielding{} False{} False{} True{} False{} True{}: {==}
    case CsYielding{} False{} False{} True{} False{} False{}: {==}
    case CsYielding{} False{} False{} False{} True{} True{}: {==}
    case CsYielding{} False{} False{} False{} True{} False{}: {==}
    case CsYielding{} False{} False{} False{} False{} True{}: {==}
    case CsYielding{} False{} False{} False{} False{} False{}: {==}
    case CsStuck{} True{} True{} True{} True{} True{}: {==}
    case CsStuck{} True{} True{} True{} True{} False{}: {==}
    case CsStuck{} True{} True{} True{} False{} True{}: {==}
    case CsStuck{} True{} True{} True{} False{} False{}: {==}
    case CsStuck{} True{} True{} False{} True{} True{}: {==}
    case CsStuck{} True{} True{} False{} True{} False{}: {==}
    case CsStuck{} True{} True{} False{} False{} True{}: {==}
    case CsStuck{} True{} True{} False{} False{} False{}: {==}
    case CsStuck{} True{} False{} True{} True{} True{}: {==}
    case CsStuck{} True{} False{} True{} True{} False{}: {==}
    case CsStuck{} True{} False{} True{} False{} True{}: {==}
    case CsStuck{} True{} False{} True{} False{} False{}: {==}
    case CsStuck{} True{} False{} False{} True{} True{}: {==}
    case CsStuck{} True{} False{} False{} True{} False{}: {==}
    case CsStuck{} True{} False{} False{} False{} True{}: {==}
    case CsStuck{} True{} False{} False{} False{} False{}: {==}
    case CsStuck{} False{} True{} True{} True{} True{}: {==}
    case CsStuck{} False{} True{} True{} True{} False{}: {==}
    case CsStuck{} False{} True{} True{} False{} True{}: {==}
    case CsStuck{} False{} True{} True{} False{} False{}: {==}
    case CsStuck{} False{} True{} False{} True{} True{}: {==}
    case CsStuck{} False{} True{} False{} True{} False{}: {==}
    case CsStuck{} False{} True{} False{} False{} True{}: {==}
    case CsStuck{} False{} True{} False{} False{} False{}: {==}
    case CsStuck{} False{} False{} True{} True{} True{}: {==}
    case CsStuck{} False{} False{} True{} True{} False{}: {==}
    case CsStuck{} False{} False{} True{} False{} True{}: {==}
    case CsStuck{} False{} False{} True{} False{} False{}: {==}
    case CsStuck{} False{} False{} False{} True{} True{}: {==}
    case CsStuck{} False{} False{} False{} True{} False{}: {==}
    case CsStuck{} False{} False{} False{} False{} True{}: {==}
    case CsStuck{} False{} False{} False{} False{} False{}: {==}

# promise: a server that holds the card with its lock and a free device, neither parked nor stopping, may load another model without queueing again.
# harm: every model switch would wait in the queue behind other jobs.
# catches: the device check the wrong way round
law cs_held_server_reopens:
  {cs_may_reopen(CsHeld{}, False{}, False{}, False{}, False{}, False{}) == True{} : Bool}

def cs_held_server_reopens():
  {==}

# promise: a grant that the waiter's exit or the holder record shows is always noticed.
# harm: a granted lock that nobody knows about keeps the card from everybody until its lease ends.
# catches: the holder record not asked (a grant just before the waiter was stopped is missed)
law cs_grant_is_seen:
  for exit_ok: Bool
  for listed: Bool
  {Bool.or(cs_granted(exit_ok, listed), Bool.not(Bool.or(exit_ok, listed))) == True{} : Bool}

def cs_grant_is_seen(exit_ok, listed):
  match exit_ok listed:
    case True{} True{}: {==}
    case True{} False{}: {==}
    case False{} True{}: {==}
    case False{} False{}: {==}

# promise: without the waiter's success and without the holder record there is no grant.
# harm: a refused server that opens the device can start beside another job.
# catches: every waiter's end counted as a grant
law cs_no_grant_without_sign:
  {cs_granted(False{}, False{}) == False{} : Bool}

def cs_no_grant_without_sign():
  {==}

# promise: the lock is never given back while the device is not free.
# harm: the lock given back over a busy device lets the next job open it on top.
# catches: the device state ignored
law cs_never_unlocks_busy:
  for +s: CsState
  {cs_may_unlock(s, False{}) == False{} : Bool}

def cs_never_unlocks_busy(s):
  match s:
    case CsOff{}: {==}
    case CsQueued{}: {==}
    case CsOpening{}: {==}
    case CsHeld{}: {==}
    case CsYielding{}: {==}
    case CsStuck{}: {==}

# promise: the lock is given back only where that ends the release.
# harm: a lock given back under a loaded engine lets the next job open the device on top.
# catches: the state not asked
law cs_unlocks_only_in_release:
  for +s: CsState
  for +free: Bool
  {Bool.and(cs_may_unlock(s, free), Bool.not(cs_unlocks(s, CsEvReleased{}))) == False{} : Bool}

def cs_unlocks_only_in_release(s, free):
  match s free:
    case CsOff{} True{}: {==}
    case CsOff{} False{}: {==}
    case CsQueued{} True{}: {==}
    case CsQueued{} False{}: {==}
    case CsOpening{} True{}: {==}
    case CsOpening{} False{}: {==}
    case CsHeld{} True{}: {==}
    case CsHeld{} False{}: {==}
    case CsYielding{} True{}: {==}
    case CsYielding{} False{}: {==}
    case CsStuck{} True{}: {==}
    case CsStuck{} False{}: {==}

# promise: a release whose device is free may give the lock back.
# harm: a lock that is never given back keeps the card from everybody.
# catches: the device state asked the wrong way round
law cs_finished_release_unlocks:
  {cs_may_unlock(CsYielding{}, True{}) == True{} : Bool}

def cs_finished_release_unlocks():
  {==}

# promise: a release is not complete while the queue still lists this server as the holder.
# harm: a server that forgets a lock it still holds queues behind itself and the card idles.
# catches: the holder record ignored (a failed unlock counted as done)
law cs_listed_lock_not_released:
  for free: Bool
  {cs_release_done(free, True{}) == False{} : Bool}

def cs_listed_lock_not_released(free):
  match free:
    case True{}: {==}
    case False{}: {==}

# promise: with the device free and the server no longer listed as the holder, the release is complete.
# harm: a release that never completes leaves the server stuck with the card free.
# catches: never complete
law cs_unlisted_lock_released:
  {cs_release_done(True{}, False{}) == True{} : Bool}

def cs_unlisted_lock_released():
  {==}

# promise: a lock that was renewed, or that the queue still lists as this server's, is not lost.
# harm: one failed renewal drops a loaded engine and the conversation's cache.
# catches: a failed renewal alone counted as lost
law cs_listed_or_renewed_not_lost:
  for renewed: Bool
  for listed: Bool
  {Bool.and(cs_lock_lost(renewed, listed), Bool.or(renewed, listed)) == False{} : Bool}

def cs_listed_or_renewed_not_lost(renewed, listed):
  match renewed listed:
    case True{} True{}: {==}
    case True{} False{}: {==}
    case False{} True{}: {==}
    case False{} False{}: {==}

# promise: a lock that cannot be renewed and is not listed as this server's is lost.
# harm: a server that keeps a broken lock's card can meet the next job on the device.
# catches: never counted as lost
law cs_broken_lock_is_lost:
  {cs_lock_lost(False{}, False{}) == True{} : Bool}

def cs_broken_lock_is_lost():
  {==}

# promise: a server that no request waits for wants no ticket, so it neither joins nor stays in the queue.
# harm: a ticket with nobody behind it takes the card from an agent and serves no one.
# catches: the request count ignored (an idle server queues)
law cs_no_ticket_without_request:
  for blocked: Bool
  for leaving: Bool
  for parked: Bool
  for stopping: Bool
  {cs_wants_ticket(0n, blocked, leaving, parked, stopping) == False{} : Bool}

def cs_no_ticket_without_request(blocked, leaving, parked, stopping):
  {==}

def cs_no_ticket.or(+w: Nat, +x: Bool, parked: Bool, stopping: Bool, e: {Bool.or(parked, stopping) == True{} : Bool}) -> {Bool.and(Nat.is_gt(w, 0n), Bool.not(Bool.or(x, Bool.or(parked, stopping)))) == False{} : Bool}:
  %Equal.sym(Bool, Bool.or(parked, stopping), True{}, e) : {Bool.and(Nat.is_gt(w, 0n), Bool.not(Bool.or(x, _))) == False{} : Bool}
  %Equal.sym(Bool, Bool.or(x, True{}), True{}, G.g_bool_or_true_r(x)) : {Bool.and(Nat.is_gt(w, 0n), Bool.not(_)) == False{} : Bool}
  G.g_bool_and_false_r(Nat.is_gt(w, 0n))

# promise: a server that is parked or stopping wants no ticket, however many requests wait.
# harm: a server that queues after the owner parked it takes the card back from the job it was parked for.
# catches: the parked switch ignored
law cs_no_ticket_when_parked:
  for +w: Nat
  for +blocked: Bool
  for +leaving: Bool
  for +b: Bool
  {Bool.or(cs_wants_ticket(w, blocked, leaving, True{}, b), cs_wants_ticket(w, blocked, leaving, b, True{})) == False{} : Bool}

def cs_no_ticket_when_parked(w, blocked, leaving, b):
  %Equal.sym(Bool, cs_wants_ticket(w, blocked, leaving, True{}, b), False{}, cs_no_ticket.or(w, Bool.or(blocked, leaving), True{}, b, {==})) : {Bool.or(_, cs_wants_ticket(w, blocked, leaving, b, True{})) == False{} : Bool}
  cs_no_ticket.or(w, Bool.or(blocked, leaving), b, True{}, G.g_bool_or_true_r(b))

# promise: in the pause after a refusal the server wants no ticket, so the requests that met the refusal fail with its reason first.
# harm: a server that queues again at once runs the queue tool in a loop against a card that a person has to look at.
# catches: the pause after a refusal ignored
law cs_no_ticket_after_refusal:
  for +w: Nat
  for leaving: Bool
  for parked: Bool
  for stopping: Bool
  {cs_wants_ticket(w, True{}, leaving, parked, stopping) == False{} : Bool}

def cs_no_ticket_after_refusal(w, leaving, parked, stopping):
  G.g_bool_and_false_r(Nat.is_gt(w, 0n))

# promise: while its last waiter is still ending, the server starts no other.
# harm: a grant to the old waiter would reach the server with the new one still in the queue, and the card be held for nobody.
# catches: the old waiter ignored
law cs_no_ticket_while_leaving:
  for +w: Nat
  for blocked: Bool
  for parked: Bool
  for stopping: Bool
  {cs_wants_ticket(w, blocked, True{}, parked, stopping) == False{} : Bool}

def cs_no_ticket_while_leaving(w, blocked, parked, stopping):
  match blocked:
    case True{}: G.g_bool_and_false_r(Nat.is_gt(w, 0n))
    case False{}: G.g_bool_and_false_r(Nat.is_gt(w, 0n))

# promise: a waiting request gets a ticket when the server is neither parked, nor stopping, nor in the pause after a refusal, nor still ending its last waiter.
# harm: a request with no ticket waits forever.
# catches: the request count compared with 1 instead of 0 (a single request never queues)
law cs_request_wants_ticket:
  for +w: Nat
  {cs_wants_ticket(1n+w, False{}, False{}, False{}, False{}) == True{} : Bool}

def cs_request_wants_ticket(w):
  {==}

# promise: a granted card is never given back while an engine loads.
# harm: giving the grant back under a load ends the queue's protection while the device is being opened.
# catches: the load ignored (a slow load loses its grant)
law cs_never_abandons_under_load:
  for +w: Nat
  for +t: Nat
  for +g: Nat
  for parked: Bool
  for stopping: Bool
  for lost: Bool
  {cs_abandons_open(True{}, w, t, g, parked, stopping, lost) == False{} : Bool}

def cs_never_abandons_under_load(w, t, g, parked, stopping, lost):
  {==}

# promise: a granted card is not given back while a request waits for it, unless the server is closing.
# harm: the request the card was granted for would queue again.
# catches: the waiting requests ignored
law cs_wanted_grant_stays:
  for loading: Bool
  for +w: Nat
  for +t: Nat
  for +g: Nat
  {cs_abandons_open(loading, 1n+w, t, g, False{}, False{}, False{}) == False{} : Bool}

def cs_wanted_grant_stays(loading, w, t, g):
  match loading:
    case True{}: {==}
    case False{}: {==}

# promise: a fresh grant is kept for the grace time, unless the server is closing, so the request it was made for can start its load.
# harm: a grant given back at once sends the server round the queue without ever loading.
# catches: the grace time ignored
law cs_fresh_grant_stays:
  for loading: Bool
  for +w: Nat
  for +t: Nat
  for +d: Nat
  {cs_abandons_open(loading, w, t, Nat.add(t, 1n+d), False{}, False{}, False{}) == False{} : Bool}

def cs_fresh_grant_stays(loading, w, t, d):
  %Equal.sym(Bool, Nat.is_le(Nat.add(t, 1n+d), t), False{}, G.g_nat_le_add_succ_false(t, d)) : {Bool.and(Bool.not(loading), Bool.and(Bool.not(Nat.is_gt(w, 0n)), _)) == False{} : Bool}
  %Equal.sym(Bool, Bool.and(Bool.not(Nat.is_gt(w, 0n)), False{}), False{}, G.g_bool_and_false_r(Bool.not(Nat.is_gt(w, 0n)))) : {Bool.and(Bool.not(loading), _) == False{} : Bool}
  G.g_bool_and_false_r(Bool.not(loading))

# promise: a granted card that no load and no request uses is given back once the grace time has passed.
# harm: a grant nobody uses keeps every other job off the card.
# catches: the grace time compared the wrong way round (a grant is never given back)
law cs_unused_grant_returns:
  for +g: Nat
  for +e: Nat
  {cs_abandons_open(False{}, 0n, Nat.add(g, e), g, False{}, False{}, False{}) == True{} : Bool}

def cs_unused_grant_returns(g, e):
  L.nat_add_le_r(g, e)

# promise: a server that is parked, stopping or has lost its lock gives a grant it does not load on back.
# harm: a stopping server leaves the card locked behind it.
# catches: the closing server ignored (the grant waits for its grace time)
law cs_closing_returns_grant:
  for +w: Nat
  for +t: Nat
  for +g: Nat
  for parked: Bool
  for stopping: Bool
  for lost: Bool
  {Bool.or(cs_abandons_open(False{}, w, t, g, parked, stopping, lost), Bool.not(Bool.or(parked, Bool.or(stopping, lost)))) == True{} : Bool}

def cs_closing_returns_grant(w, t, g, parked, stopping, lost):
  match parked stopping lost:
    case True{} True{} True{}: {==}
    case True{} True{} False{}: {==}
    case True{} False{} True{}: {==}
    case True{} False{} False{}: {==}
    case False{} True{} True{}: {==}
    case False{} True{} False{}: {==}
    case False{} False{} True{}: {==}
    case False{} False{} False{}: G.g_bool_or_true_r(cs_abandons_open(False{}, w, t, g, False{}, False{}, False{}))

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

# promise: a park or a lost lock releases an engine that runs no request.
# harm: a server whose lock was broken, or that was asked to park, keeps its engine on a card that is no longer its own.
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

# promise: hold keeps the card through every idle rule, a waiting job included (only a park or a lost lock releases it).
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

# promise: with nobody waiting, no park asked for and the lock not lost, the card is not released before the long release time.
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
