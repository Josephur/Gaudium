# Enqueue-ahead K = 0 decode (`engine/qwen3_k0pipe.rs`).
#
# The plain K = 0 loop is a host round trip per token. The enqueue-ahead loop submits the next
# step while the current one runs, and that step reads its predecessor's token on the card. Its
# stream is the plain loop's only when the card picks every token by itself and the host has
# nothing to do between two steps. A launch the runtime accepted runs to its end (a stream has
# no cancel), so a step enqueued behind the one that ends the answer is waited for and dropped.
#
# Decided here:
#   - which requests may take the loop (`step_ahead_allowed`, from `step_card_feeds` and
#     `step_host_turn`);
#   - whether the loop may enqueue one more step (`step_ahead_may_launch`): never past the
#     step's token buffers, never for a token the request's budget does not allow, and only
#     behind an empty queue until the request has produced `hold` tokens, so that an answer
#     shorter than that ends with nothing queued behind its last step.
#
# Penalties, a logit bias and a grammar (`pen_path_allowed`) and a circuit breaker's nudges
# (`cb_fast_paths_kept`) keep a request off this loop by their own rules.

import Base
import lemmas.bend as G

# ============================================================================
# 1. Which requests may decode enqueue-ahead
# ============================================================================

# Does the card pick a step's token by itself, so that the next step can read it on the card?
# sampled:      the request samples (a temperature above zero)
# card_sampler: the on-card sampler serves the request (its steps sample inside the launch)
def step_card_feeds(sampled: Bool, card_sampler: Bool) -> Bool:
  match sampled:
    case False{}:
      True{}
    case True{}:
      card_sampler

# promise: A sampled request that the on-card sampler does not serve is never called card-fed.
# harm: its next step would continue from the card's argmax instead of the token the host sampled.
# catches: the sampler test dropped (every request is card-fed)
law step_card_feeds_needs_sampler: for sampled: Bool {Bool.and(step_card_feeds(sampled, False{}), sampled) == False{} : Bool}
def step_card_feeds_needs_sampler(sampled):
  match sampled:
    case False{}: {==}
    case True{}: {==}

# promise: A greedy request is card-fed with or without the on-card sampler.
# catches: no request is ever card-fed (a constant False)
law step_card_feeds_greedy: for card_sampler: Bool {step_card_feeds(False{}, card_sampler) == True{} : Bool}
def step_card_feeds_greedy(card_sampler):
  {==}

# promise: A request the on-card sampler serves is card-fed, sampled or not.
# catches: a sampled request is never card-fed (False in the sampled case)
law step_card_feeds_sampler_serves: for sampled: Bool {step_card_feeds(sampled, True{}) == True{} : Bool}
def step_card_feeds_sampler_serves(sampled):
  match sampled:
    case False{}: {==}
    case True{}: {==}

# Does the host have a turn between two steps of the request, or inside one?
# forced:  teacher forcing may replace the token a step yields
# plain:   the request asks for the plain loop
# recheck: the host samples every row again from the card's logits (`sample_check`)
# gates:   a step waits for the host inside the launch (the slot tier of a routed MoE trunk)
def step_host_turn(forced: Bool, plain: Bool, recheck: Bool, gates: Bool) -> Bool:
  Bool.or(forced, Bool.or(plain, Bool.or(recheck, gates)))

# promise: Teacher forcing is a host turn, whatever else the request asks for.
# harm: a step enqueued ahead would continue from the token the card picked, not the forced one.
# catches: the forced term dropped from the disjunction
law step_host_turn_forced: for plain: Bool for recheck: Bool for gates: Bool {step_host_turn(True{}, plain, recheck, gates) == True{} : Bool}
def step_host_turn_forced(plain, recheck, gates):
  {==}

# promise: A request that asks for the plain loop has a host turn.
# catches: the plain term dropped from the disjunction
law step_host_turn_plain: for forced: Bool for recheck: Bool for gates: Bool {step_host_turn(forced, True{}, recheck, gates) == True{} : Bool}
def step_host_turn_plain(forced, recheck, gates):
  match forced:
    case True{}: {==}
    case False{}: {==}

# promise: A request whose rows the host samples again has a host turn.
# harm: the step enqueued behind a row overwrites its logits before the host reads them.
# catches: the recheck term dropped from the disjunction
law step_host_turn_recheck: for forced: Bool for plain: Bool for gates: Bool {step_host_turn(forced, plain, True{}, gates) == True{} : Bool}
def step_host_turn_recheck(forced, plain, gates):
  match forced:
    case True{}: {==}
    case False{}:
      match plain:
        case True{}: {==}
        case False{}: {==}

# promise: A step that waits for the host inside its launch is a host turn.
# catches: the gates term dropped from the disjunction
law step_host_turn_gates: for forced: Bool for plain: Bool for recheck: Bool {step_host_turn(forced, plain, recheck, True{}) == True{} : Bool}
def step_host_turn_gates(forced, plain, recheck):
  match forced:
    case True{}: {==}
    case False{}:
      match plain:
        case True{}: {==}
        case False{}:
          match recheck:
            case True{}: {==}
            case False{}: {==}

# promise: With nothing else asked for, teacher forcing alone decides whether the host has a turn.
# catches: every request has a host turn (a constant True)
law step_host_turn_free: for forced: Bool {step_host_turn(forced, False{}, False{}, False{}) == forced : Bool}
def step_host_turn_free(forced):
  match forced:
    case True{}: {==}
    case False{}: {==}

# May a request's K = 0 decode enqueue a step while its predecessor runs?
# enabled:    the engine's switch for the loop is on
# card_feeds: `step_card_feeds`
# host_turn:  `step_host_turn`
def step_ahead_allowed(enabled: Bool, card_feeds: Bool, host_turn: Bool) -> Bool:
  Bool.and(enabled, Bool.and(card_feeds, Bool.not(host_turn)))

# promise: A request with a host turn never decodes enqueue-ahead.
# harm: its stream would differ from the plain loop's.
# catches: the host turn ignored
law step_ahead_refuses_host_turn: for enabled: Bool for card_feeds: Bool {step_ahead_allowed(enabled, card_feeds, True{}) == False{} : Bool}
def step_ahead_refuses_host_turn(enabled, card_feeds):
  match enabled:
    case False{}: {==}
    case True{}:
      match card_feeds:
        case False{}: {==}
        case True{}: {==}

# promise: A request that is not card-fed never decodes enqueue-ahead.
# harm: a token the host picks would not reach the step that is already queued.
# catches: the card-fed test dropped
law step_ahead_needs_card_feed: for enabled: Bool for host_turn: Bool {step_ahead_allowed(enabled, False{}, host_turn) == False{} : Bool}
def step_ahead_needs_card_feed(enabled, host_turn):
  match enabled:
    case False{}: {==}
    case True{}: {==}

# promise: With the engine's switch off no request decodes enqueue-ahead.
# catches: the switch ignored
law step_ahead_needs_switch: for card_feeds: Bool for host_turn: Bool {step_ahead_allowed(False{}, card_feeds, host_turn) == False{} : Bool}
def step_ahead_needs_switch(card_feeds, host_turn):
  {==}

# promise: For a card-fed request without a host turn the switch alone decides.
# catches: every request refused (a constant False)
law step_ahead_free_request_runs: for enabled: Bool {step_ahead_allowed(enabled, True{}, False{}) == enabled : Bool}
def step_ahead_free_request_runs(enabled):
  match enabled:
    case False{}: {==}
    case True{}: {==}

# ============================================================================
# 2. Whether one more step may be enqueued
# ============================================================================

# in_flight: steps enqueued and not yet collected
# remaining: tokens the request's budget still allows (the tokens of the steps in flight included)
# collected: tokens the request has produced
# hold:      tokens a request produces before a step may be enqueued behind another
# buffers:   token buffers the step alternates between (a step writes the one its successor reads)
def step_ahead_may_launch(+in_flight: Nat, +remaining: Nat, +collected: Nat, +hold: Nat, +buffers: Nat) -> Bool:
  Bool.and(
    Bool.and(Nat.is_lt(in_flight, buffers), Nat.is_lt(in_flight, remaining)),
    Bool.or(Nat.is_le(hold, collected), Nat.is_eq(in_flight, 0n))
  )

# promise: A step is never enqueued while as many steps are in flight as the step has token buffers.
# harm: it would overwrite a token the host has not read yet.
# catches: the buffer bound taken one too high (Nat.is_le(in_flight, buffers))
law step_ahead_launch_inside_buffers:
  for +in_flight: Nat for +remaining: Nat for +collected: Nat for +hold: Nat for +buffers: Nat
  {Bool.and(step_ahead_may_launch(in_flight, remaining, collected, hold, buffers), Nat.is_le(buffers, in_flight)) == False{} : Bool}

def step_ahead_launch_inside_buffers(in_flight, remaining, collected, hold, buffers):
  G.g_and_guard(
    Bool.and(Nat.is_lt(in_flight, buffers), Nat.is_lt(in_flight, remaining)),
    Bool.or(Nat.is_le(hold, collected), Nat.is_eq(in_flight, 0n)),
    Nat.is_le(buffers, in_flight),
    G.g_and_guard(
      Nat.is_lt(in_flight, buffers),
      Nat.is_lt(in_flight, remaining),
      Nat.is_le(buffers, in_flight),
      G.g_lt_le_excl(in_flight, buffers)
    )
  )

# promise: A step is never enqueued for a token the request's budget does not allow.
# harm: it would write a cache row past the tokens the request was admitted for.
# catches: the budget test dropped
law step_ahead_launch_inside_budget:
  for +in_flight: Nat for +remaining: Nat for +collected: Nat for +hold: Nat for +buffers: Nat
  {Bool.and(step_ahead_may_launch(in_flight, remaining, collected, hold, buffers), Nat.is_le(remaining, in_flight)) == False{} : Bool}

def step_ahead_launch_inside_budget(in_flight, remaining, collected, hold, buffers):
  G.g_and_guard(
    Bool.and(Nat.is_lt(in_flight, buffers), Nat.is_lt(in_flight, remaining)),
    Bool.or(Nat.is_le(hold, collected), Nat.is_eq(in_flight, 0n)),
    Nat.is_le(remaining, in_flight),
    G.g_and_tail(
      Nat.is_lt(in_flight, buffers),
      Nat.is_lt(in_flight, remaining),
      Nat.is_le(remaining, in_flight),
      G.g_lt_le_excl(in_flight, remaining)
    )
  )

# promise: Until a request has produced its hold of tokens, no step is enqueued behind another.
# harm: an answer shorter than the hold would end with a step still queued, and wait for it.
# catches: the hold ignored (a second step enqueued from the first token on)
law step_ahead_hold_single:
  for +in_flight: Nat for +remaining: Nat for +collected: Nat for +short: Nat for +buffers: Nat
  {step_ahead_may_launch(1n+in_flight, remaining, collected, Nat.add(collected, 1n+short), buffers) == False{} : Bool}

def step_ahead_hold_single(in_flight, remaining, collected, short, buffers):
  %Equal.sym(Bool, Nat.is_le(Nat.add(collected, 1n+short), collected), False{}, G.g_nat_le_add_succ_false(collected, short)) : {Bool.and(Bool.and(Nat.is_lt(1n+in_flight, buffers), Nat.is_lt(1n+in_flight, remaining)), Bool.or(_, Nat.is_eq(1n+in_flight, 0n))) == False{} : Bool}
  G.g_bool_and_false_r(Bool.and(Nat.is_lt(1n+in_flight, buffers), Nat.is_lt(1n+in_flight, remaining)))

# promise: With nothing in flight, a token left in the budget and a token buffer, a step may be enqueued.
# catches: every launch refused (a constant False)
law step_ahead_idle_launches:
  for +remaining: Nat for +collected: Nat for +hold: Nat for +buffers: Nat
  {step_ahead_may_launch(0n, 1n+remaining, collected, hold, 1n+buffers) == True{} : Bool}

def step_ahead_idle_launches(remaining, collected, hold, buffers):
  G.g_bool_or_true_r(Nat.is_le(hold, collected))
