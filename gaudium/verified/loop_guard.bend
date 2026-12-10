# Verified Repetition Guard (the server's default-on stop for a reply that repeats itself)
# Formally specifies and proves the decisions the server makes for every token of a reply it
# watches for a repetition loop (`gaudium/src/server/loop_guard.rs`):
#   - Whether a request is watched at all (a request that asks for no repeats is not)
#   - How the run of one period changes with a token: the run counts the tokens in a row that
#     equal the token one period before them, so a run of `r` at period `p` says that the last
#     `r + p` tokens of the reply repeat every `p` tokens
#   - Whether a run has reached its threshold. The threshold of a period is `cb_loop_need` of
#     `circuit_breaker.bend` (whole repeats of the period and a span of tokens; 0 = never)
#   - Which tokens the guard reads: none after its cut, and none that a launch still delivers
#     after the generation ended (a stop string, the call limit). A launch of one token never
#     delivers such a token, so reading it would make the cut depend on the decode method
#   - What the guard does with the answer: a reply goes on until a run trips, then it is cut, and
#     a cut reply stays cut (no later token is kept, whatever the launch that carried the
#     tripping token still delivers)
# How the cut ends the generation for the client is `gen_end_guarded` of `tool_calls.bend`.
#
# The guard reads only the reply's own tokens, in order. Two runs that generate the same tokens
# are therefore cut at the same token, whatever the decode method, the draft width or the lane.
# The search itself (the history window, one run per period) is host code with Rust tests against
# a plain reference.

import Base
import nat_lemmas.bend as L
import circuit_breaker.bend as CB

# ============================================================================
# 1. Helper lemmas (erased before Rust codegen)
# ============================================================================

def lg_le_succ_add_false(+run: Nat, k: Nat) -> {Nat.is_le(1n+Nat.add(run, k), run) == False{} : Bool}:
  match run:
    case 0n:
      {==}
    case 1n+rp:
      lg_le_succ_add_false(rp, k)

# ============================================================================
# 2. Watching, runs and thresholds
# ============================================================================

# The guard watches a request that asks for at least one repeat (`repeats` 0 = the guard is off).
def lg_watches(repeats: Nat) -> Bool:
  Nat.is_gt(repeats, 0n)

# The run of one period after a token. `same`: the token equals the token one period before it.
def lg_run_step(run: Nat, same: Bool) -> Nat:
  match same:
    case True{}:
      1n+run
    case False{}:
      0n

# A run has reached the threshold of its period (`need`, from `cb_loop_need`: 0 = never).
def lg_run_trips(run: Nat, +need: Nat) -> Bool:
  Bool.and(Nat.is_gt(need, 0n), Nat.is_le(need, run))

# ============================================================================
# 3. The guard of one generation
# ============================================================================

type LgState is Data:
  LgWatch{}  # every token so far was kept
  LgCut{}    # a run tripped: the reply ends with the token that tripped it

# The guard of a generation that begins: it has read no token.
def lg_begin() -> LgState:
  LgWatch{}

def lg_is_cut(st: LgState) -> Bool:
  match st:
    case LgWatch{}:
      False{}
    case LgCut{}:
      True{}

def lg_step_watch(trips: Bool) -> LgState:
  match trips:
    case True{}:
      LgCut{}
    case False{}:
      LgWatch{}

# Does the guard read the token it is handed (does the token count for the runs)? `stopped`: the
# generation had ended before this token (its parser met a stop string or the call limit), and
# the launch that carried the end still delivers the token. (After the cut nothing is read
# either: that only saves work, the token is dropped whatever the runs say.)
def lg_reads(st: LgState, stopped: Bool) -> Bool:
  match st:
    case LgCut{}:
      False{}
    case LgWatch{}:
      Bool.not(stopped)

# The guard after a token it was handed. `trips`: the guard read the token and a run tripped
# with it.
def lg_step(st: LgState, trips: Bool) -> LgState:
  match st:
    case LgCut{}:
      LgCut{}
    case LgWatch{}:
      lg_step_watch(trips)

# ============================================================================
# 4. Laws
# ============================================================================

# promise: a guard that has been handed no token has not cut its reply.
# harm: every token of every watched reply would be dropped: the server would answer nothing.
# catches: lg_begin returns LgCut{} (a generation begins cut)
law lg_begin_not_cut:
  {lg_is_cut(lg_begin()) == False{} : Bool}

def lg_begin_not_cut():
  {==}

# promise: the guard reads the tokens of a reply that began and has not ended.
# harm: no token would count for a run, so no loop would ever be cut: the guard would do nothing.
# catches: lg_reads answers False{} for LgWatch{} (no token is read)
law lg_running_reply_is_read:
  {lg_reads(lg_begin(), False{}) == True{} : Bool}

def lg_running_reply_is_read():
  {==}

# promise: the guard reads no token that arrives after the generation ended, whatever its state.
# harm: a launch of several tokens that carried a stop string would trip the guard with tokens a one-token launch never delivers: the same reply would end at its stop string under K = 0 and as a cut under speculation.
# catches: lg_reads answers True{} for LgWatch{} whatever stopped is (the tokens after a stop string count for the runs)
law lg_ended_reply_not_read:
  for st: LgState
  {lg_reads(st, True{}) == False{} : Bool}

def lg_ended_reply_not_read(st):
  match st:
    case LgWatch{}:
      {==}
    case LgCut{}:
      {==}

# promise: a reply the guard cut stays cut, whatever tokens arrive after the cut.
# harm: the rest of the launch that carried the tripping token would be written to the client again, and a wider draft would write more of it: the cut would depend on the decode method.
# catches: lg_step answers lg_step_watch(trips) for LgCut too (a later token that trips nothing puts the reply back to LgWatch)
law lg_cut_absorbing:
  for t: Bool
  {lg_is_cut(lg_step(LgCut{}, t)) == True{} : Bool}

def lg_cut_absorbing(t):
  {==}

# promise: a watched reply whose token trips no run is not cut.
# harm: a reply that never repeated itself would end early.
# catches: lg_step_watch answers LgCut{} for False{} (every watched reply is cut at its first token)
law lg_no_trip_no_cut:
  {lg_is_cut(lg_step(LgWatch{}, False{})) == False{} : Bool}

def lg_no_trip_no_cut():
  {==}

# promise: a watched reply is cut by the token that trips a run.
# harm: a looping reply would run on to its token limit: the guard would do nothing.
# catches: lg_step_watch answers LgWatch{} for True{} (the guard never cuts)
law lg_trip_cuts:
  {lg_is_cut(lg_step(LgWatch{}, True{})) == True{} : Bool}

def lg_trip_cuts():
  {==}

# promise: a token that differs from the token one period before it ends the run of that period.
# harm: matches scattered through an ordinary reply would add up to a threshold and cut it.
# catches: lg_run_step returns run unchanged for False{} (the run survives a mismatch)
law lg_run_mismatch_resets:
  for run: Nat
  {lg_run_step(run, False{}) == 0n : Nat}

def lg_run_mismatch_resets(run):
  {==}

# promise: a token that equals the token one period before it makes the run of that period exactly one longer.
# harm: a run that grew by more would cut a reply before it repeated as often as the threshold says; one that did not grow would never cut.
# catches: lg_run_step returns 2n+run for True{} (a match counted twice)
law lg_run_match_counts_once:
  for run: Nat
  {lg_run_step(run, True{}) == 1n+run : Nat}

def lg_run_match_counts_once(run):
  {==}

# promise: a run below its threshold never trips.
# harm: a reply would be cut before it repeated its period as often, and over as many tokens, as the threshold says.
# catches: lg_run_trips compares with Nat.is_ge(need, run) (every run at or below its threshold trips)
law lg_below_need_never_trips:
  for +run: Nat
  for k: Nat
  {lg_run_trips(run, 1n+Nat.add(run, k)) == False{} : Bool}

def lg_below_need_never_trips(run, k):
  %Equal.sym(Bool, Nat.is_le(1n+Nat.add(run, k), run), False{}, lg_le_succ_add_false(run, k)) : {Bool.and(True{}, _) == False{} : Bool}
  {==}

# promise: a run at or past a threshold that is not zero trips.
# harm: a loop that reached its threshold would go on: the guard would not end it.
# catches: lg_run_trips compares with Nat.is_lt(need, run) (a run exactly at its threshold does not trip)
law lg_at_need_trips:
  for +np: Nat
  for k: Nat
  {lg_run_trips(Nat.add(1n+np, k), 1n+np) == True{} : Bool}

def lg_at_need_trips(np, k):
  %Equal.sym(Bool, Nat.is_le(1n+np, Nat.add(1n+np, k)), True{}, L.nat_add_le_r(1n+np, k)) : {Bool.and(True{}, _) == True{} : Bool}
  {==}

# promise: a threshold of zero (the guard is off for that period) never trips, whatever the run.
# harm: a request that turned the guard off would be cut at its first token.
# catches: lg_run_trips drops the Nat.is_gt(need, 0n) test (zero is at or below every run)
law lg_zero_need_never_trips:
  for run: Nat
  {lg_run_trips(run, 0n) == False{} : Bool}

def lg_zero_need_never_trips(run):
  {==}

# promise: a request the guard does not watch has no threshold at any period, so leaving its detector out cuts nothing the detector would have cut.
# harm: a request that asked for repeats would run unwatched, and its loop would go on to the token limit.
# catches: lg_watches compares with Nat.is_gt(repeats, 1n) (a request asking for one repeat is not watched)
law lg_unwatched_has_no_need:
  for +repeats: Nat
  for +period: Nat
  for +span: Nat
  {Bool.or(lg_watches(repeats), Nat.is_eq(CB.cb_loop_need(period, repeats, span), 0n)) == True{} : Bool}

def lg_unwatched_has_no_need(repeats, period, span):
  match repeats:
    case 0n:
      {==}
    case 1n+rp:
      {==}
