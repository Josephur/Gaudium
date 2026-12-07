# Low-latency wait (`--busy-wait`, `synapse/wait_poll.rs`).
#
# A wait for device work normally sleeps in the driver until the completion interrupt wakes the
# thread. With `--busy-wait <us>` a wait first polls the runtime's query call, which reads the
# completion counter the driver maps into the process, for at most a budget of microseconds.
# The blocking wait is then called in every case: it returns at once when the work has
# finished, and it alone reports a stalled, failed or reset device. The spin can only come
# before it, never replace it.
#
# Decided here:
#   - the budget a wait may spin for (`wait_spin_budget`): never more than was asked for and
#     never more than the cap;
#   - whether a wait polls at all (`wait_polls`): never with the mode off, without the query
#     call, or on a device whose drain an earlier wait could not confirm;
#   - what a wait does after a poll (`wait_after_poll`): it polls again only while the work is
#     busy and the budget lasts.

import Base
import nat_lemmas.bend as L
import lemmas.bend as G

# ============================================================================
# 1. The spin budget
# ============================================================================

# The longest a wait may spin before it blocks, in microseconds.
def wait_spin_cap_us() -> Nat:
  250000n

# The spin budget of every wait, in microseconds, for the budget that was asked for (0: off).
def wait_spin_budget(+asked: Nat) -> Nat:
  Nat.min(asked, wait_spin_cap_us())

# promise: A wait never spins for longer than the cap, whatever budget was asked for.
# harm: a wait of a stalled device would burn a core for as long as the option says before the blocking wait can report the stall.
# catches: the cap dropped (the budget that was asked for is returned as it is)
law wait_spin_budget_capped:
  for +asked: Nat
  {Nat.is_le(wait_spin_budget(asked), wait_spin_cap_us()) == True{} : Bool}

def wait_spin_budget_capped(asked):
  L.nat_min_le_r(asked, wait_spin_cap_us())

# promise: A wait never spins for longer than was asked for, so a budget of zero stays zero.
# harm: the mode would spin with the option off or spin longer than the operator allowed.
# catches: a constant budget (the cap, whatever was asked for)
law wait_spin_budget_within_asked:
  for +asked: Nat
  {Nat.is_le(wait_spin_budget(asked), asked) == True{} : Bool}

def wait_spin_budget_within_asked(asked):
  L.nat_min_le_l(asked, wait_spin_cap_us())

# promise: A budget that was asked for is never turned into no budget.
# catches: a constant zero (the option accepted and the mode silently off)
law wait_spin_budget_kept_on:
  for +more: Nat
  {Nat.is_eq(wait_spin_budget(1n+more), 0n) == False{} : Bool}

def wait_spin_budget_kept_on(more):
  {==}

# ============================================================================
# 2. Whether a wait polls
# ============================================================================

# Does a wait poll the query call before it blocks?
# budget:    the wait's spin budget (`wait_spin_budget`)
# can_query: the runtime has the query call for this kind of wait
# undrained: an earlier wait of the device failed, so its drain is unconfirmed
def wait_polls(+budget: Nat, can_query: Bool, undrained: Bool) -> Bool:
  Bool.and(Nat.is_gt(budget, 0n), Bool.and(can_query, Bool.not(undrained)))

# promise: With a budget of zero no wait polls.
# harm: the default mode would no longer be the blocking wait alone.
# catches: the budget test dropped
law wait_polls_off_never:
  for can_query: Bool
  for undrained: Bool
  {wait_polls(0n, can_query, undrained) == False{} : Bool}

def wait_polls_off_never(can_query, undrained):
  {==}

# promise: A wait never polls when the runtime lacks the query call.
# harm: the shell would call a function the runtime does not have.
# catches: the query test dropped
law wait_polls_needs_query:
  for +budget: Nat
  for undrained: Bool
  {wait_polls(budget, False{}, undrained) == False{} : Bool}

def wait_polls_needs_query(budget, undrained):
  match budget:
    case 0n: {==}
    case 1n+p: {==}

# promise: A wait of a device whose drain is unconfirmed never polls.
# harm: every later wait of a failed device would spin for its whole budget before the blocking wait reports the failure again.
# catches: the undrained test dropped
law wait_polls_never_undrained:
  for +budget: Nat
  for can_query: Bool
  {wait_polls(budget, can_query, True{}) == False{} : Bool}

def wait_polls_never_undrained(budget, can_query):
  match budget:
    case 0n: {==}
    case 1n+p:
      match can_query:
        case False{}: {==}
        case True{}: {==}

# promise: With a budget, the query call and a drained device, a wait polls.
# catches: no wait ever polls (a constant False)
law wait_polls_when_free:
  for +more: Nat
  {wait_polls(1n+more, True{}, False{}) == True{} : Bool}

def wait_polls_when_free(more):
  {==}

# ============================================================================
# 3. After a poll
# ============================================================================

# What the query call said.
type WaitPoll is Data:
  # the work is still running
  PollBusy{}
  # the work has finished
  PollReady{}
  # the query itself failed
  PollFault{}

# What a wait does next.
type WaitNext is Data:
  # poll once more
  WaitAgain{}
  # call the blocking wait, which returns the wait's status
  WaitBlock{}

# What a wait does after a poll.
# poll:   what the query call said
# spent:  microseconds since the wait began
# budget: the wait's spin budget (`wait_spin_budget`)
def wait_after_poll(poll: WaitPoll, +spent: Nat, +budget: Nat) -> WaitNext:
  match poll:
    case PollReady{}:
      WaitBlock{}
    case PollFault{}:
      WaitBlock{}
    case PollBusy{}:
      Bool.pick(WaitNext, Nat.is_lt(spent, budget), WaitAgain{}, WaitBlock{})

# promise: A wait that has spun for its budget goes to the blocking wait, whatever the poll said.
# harm: a wait of a stalled or reset device would spin for ever, and the failure the blocking wait reports would never surface.
# catches: the budget test dropped (a busy poll always polls again)
law wait_spin_ends_at_budget:
  for poll: WaitPoll
  for +budget: Nat
  for over: Nat
  {wait_after_poll(poll, Nat.add(budget, over), budget) == WaitBlock{} : WaitNext}

def wait_spin_ends_at_budget(poll, budget, over):
  match poll:
    case PollReady{}: {==}
    case PollFault{}: {==}
    case PollBusy{}:
      %Equal.sym(Bool, Nat.is_lt(Nat.add(budget, over), budget), False{}, G.g_nat_lt_add_r_false(budget, over)) : {Bool.pick(WaitNext, _, WaitAgain{}, WaitBlock{}) == WaitBlock{} : WaitNext}
      {==}

# promise: A poll that says the work has finished ends the spin.
# harm: a finished step would be waited for until the end of the budget, later than the blocking wait alone.
# catches: a finished poll treated as busy
law wait_ready_blocks:
  for +spent: Nat
  for +budget: Nat
  {wait_after_poll(PollReady{}, spent, budget) == WaitBlock{} : WaitNext}

def wait_ready_blocks(spent, budget):
  {==}

# promise: A query that fails ends the spin, and the blocking wait reports the device.
# harm: a failing query would be called again and again while the device's failure waits to be reported.
# catches: a failed poll treated as busy
law wait_fault_blocks:
  for +spent: Nat
  for +budget: Nat
  {wait_after_poll(PollFault{}, spent, budget) == WaitBlock{} : WaitNext}

def wait_fault_blocks(spent, budget):
  {==}

# promise: A busy poll at the start of a wait that has a budget polls again.
# catches: no wait ever polls a second time (a constant WaitBlock)
law wait_busy_spins_at_start:
  for +more: Nat
  {wait_after_poll(PollBusy{}, 0n, 1n+more) == WaitAgain{} : WaitNext}

def wait_busy_spins_at_start(more):
  {==}
