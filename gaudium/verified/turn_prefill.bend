# Slice — Verified Turn Prefill
# Formally specifies and proves the decisions of the opt-in turn prefill (`--turn-prefill`): after
# a reply, the server prefills the opening of the conversation's next turn (the conversation with
# that reply, up to where the next message starts) while the card is idle, so the next request
# resumes from the engine's prefix positions instead of prefilling the previous reply again.
#   - Whether a finished reply leaves a turn prefill pending (the feature is on, the model runs one
#     lane, the conversation has no images, the reply ended whole, and the opening is longer than
#     the prompt the reply came from and fits the served context)
#   - Whether a pending turn prefill starts now (the engine is ready and holds that model, and no
#     request runs or waits for the card)
#
# What the prefill writes is the engine's ordinary prefill of a prompt: the prefix reuse rules
# (`prefix_reuse.bend`) decide which rows a later request takes over, so this file decides only
# when the work runs. Counts are tokens.

import Base

# ============================================================================
# 1. Helpers
# ============================================================================

# (c + k) < c never holds.
def tp_add_not_lt(c: Nat, k: Nat) -> {False{} == Nat.is_lt(Nat.add(c, k), c) : Bool}:
  match c:
    case 0n:
      match k:
        case 0n: {==}
        case 1n+kp: {==}
    case 1n+cp:
      tp_add_not_lt(cp, k)

def tp_and1_false(a: Bool) -> {Bool.and(a, False{}) == False{} : Bool}:
  match a:
    case True{}: {==}
    case False{}: {==}

# (a and b) and not a never holds.
def tp_and_not_self(a: Bool, b: Bool) -> {Bool.and(Bool.and(a, b), Bool.not(a)) == False{} : Bool}:
  match a:
    case True{}: tp_and1_false(b)
    case False{}: {==}

def tp_and2_false(a: Bool, b: Bool) -> {Bool.and(a, Bool.and(b, False{})) == False{} : Bool}:
  match a:
    case True{}: tp_and1_false(b)
    case False{}: {==}

def tp_and3_false(a: Bool, b: Bool, c: Bool) -> {Bool.and(a, Bool.and(b, Bool.and(c, False{}))) == False{} : Bool}:
  match a:
    case True{}: tp_and2_false(b, c)
    case False{}: {==}

def tp_and4_false(a: Bool, b: Bool, c: Bool, d: Bool) -> {Bool.and(a, Bool.and(b, Bool.and(c, Bool.and(d, False{})))) == False{} : Bool}:
  match a:
    case True{}: tp_and3_false(b, c, d)
    case False{}: {==}

# ============================================================================
# 2. A finished reply: is a turn prefill made pending?
# ============================================================================

# The next turn's opening fits: it is longer than the prompt the reply came from (else nothing is
# left to prefill) and the engine can prefill it within the served context (a prompt of n tokens
# needs n < max_ctx, room for the token its readout picks).
def tp_fits(+n_next: Nat, +n_prompt: Nat, +max_ctx: Nat) -> Bool:
  Bool.and(Nat.is_lt(n_next, max_ctx), Nat.is_lt(n_prompt, n_next))

# The part decided before the opening is rendered (the shell renders nothing when it is false).
# flag:     the server was started with --turn-prefill
# media:    the conversation holds images or videos (their rows need the vision tower's output)
# ended:    the reply ended and was written whole (not cancelled, not failed): the client can send
#           it back in its next turn
# lanes:    the model's lanes (--parallel); the prefill runs on the single-stream engine only
def tp_may_offer(flag: Bool, media: Bool, ended: Bool, lanes: Nat) -> Bool:
  Bool.and(flag, Bool.and(Bool.not(media), Bool.and(ended, Nat.is_eq(lanes, 1n))))

# The whole decision, once the opening is rendered: the same facts (media now also counts what
# the rendering carries), and the opening fits.
# n_next:   tokens of the next turn's opening
# n_prompt: tokens of the prompt the reply came from
# max_ctx:  the model's served context
def tp_wanted(flag: Bool, media: Bool, ended: Bool, lanes: Nat, n_next: Nat, n_prompt: Nat, max_ctx: Nat) -> Bool:
  Bool.and(tp_may_offer(flag, media, ended, lanes), tp_fits(n_next, n_prompt, max_ctx))

# promise: a server started without --turn-prefill never prefills a turn on its own.
# harm: the card runs work nobody asked for, and the prefix positions an operator relies on change.
# catches: tp_may_offer drops the flag from its conjunction, so every reply leaves a turn prefill pending
law tp_offer_needs_flag:
  for +m: Bool
  for +e: Bool
  for +l: Nat
  {tp_may_offer(False{}, m, e, l) == False{} : Bool}

def tp_offer_needs_flag(m, e, l):
  {==}

# promise: a turn prefill never covers a conversation with images or videos.
# harm: the prefill would write the image positions without the vision tower's embeddings, and the next request could take over wrong rows.
# catches: tp_may_offer ignores media (Bool.not(media) replaced by True{}), so a conversation with an image is prefilled as text
law tp_offer_refuses_media:
  for +f: Bool
  for +e: Bool
  for +l: Nat
  {tp_may_offer(f, True{}, e, l) == False{} : Bool}

def tp_offer_refuses_media(f, e, l):
  tp_and1_false(f)

# promise: a reply that did not end whole (a cancel, an error) leaves no turn prefill.
# harm: the opening of a turn that will not follow is prefilled, and a cancelled reply keeps the card busy after the client left.
# catches: tp_may_offer ignores ended, so a cancelled reply still starts a prefill
law tp_offer_needs_an_ended_reply:
  for +f: Bool
  for +m: Bool
  for +l: Nat
  {tp_may_offer(f, m, False{}, l) == False{} : Bool}

def tp_offer_needs_an_ended_reply(f, m, l):
  tp_and2_false(f, Bool.not(m))

# promise: a model served with several lanes never gets a turn prefill.
# harm: the prefill would run on the single-stream path beside a lane session that owns the engine's state.
# catches: tp_may_offer drops the lane test (Nat.is_eq(lanes, 1n) replaced by True{}), so a model with lanes is prefilled
law tp_offer_one_lane_only:
  for +f: Bool
  for +m: Bool
  for +e: Bool
  for +l: Nat
  {tp_may_offer(f, m, e, Nat.add(2n, l)) == False{} : Bool}

def tp_offer_one_lane_only(f, m, e, l):
  tp_and3_false(f, Bool.not(m), e)

# promise: the whole decision never wants a turn prefill the first part would not offer.
# harm: a conversation with images, a model with lanes, or a server without the flag gets a prefill after its opening is rendered.
# catches: tp_wanted drops tp_may_offer from its conjunction (only tp_fits left), so the offer rules are skipped once rendered
law tp_wanted_needs_the_offer:
  for +f: Bool
  for +m: Bool
  for +e: Bool
  for +l: Nat
  for +n: Nat
  for +p: Nat
  for +c: Nat
  {Bool.and(tp_wanted(f, m, e, l, n, p, c), Bool.not(tp_may_offer(f, m, e, l))) == False{} : Bool}

def tp_wanted_needs_the_offer(f, m, e, l, n, p, c):
  tp_and_not_self(tp_may_offer(f, m, e, l), tp_fits(n, p, c))

# promise: a turn prefill is never longer than the engine can prefill within the served context.
# harm: the engine is handed a prompt past its context: refused, or rows written past the planned KV.
# catches: tp_fits tests Nat.is_le(n_next, max_ctx), so an opening of exactly max_ctx tokens is prefilled
law tp_wanted_fits_the_context:
  for +f: Bool
  for +m: Bool
  for +e: Bool
  for +l: Nat
  for +c: Nat
  for +k: Nat
  for +p: Nat
  {tp_wanted(f, m, e, l, Nat.add(c, k), p, c) == False{} : Bool}

def tp_wanted_fits_the_context(f, m, e, l, c, k, p):
  %tp_add_not_lt(c, k) : {Bool.and(tp_may_offer(f, m, e, l), Bool.and(_, Nat.is_lt(p, Nat.add(c, k)))) == False{} : Bool}
  tp_and1_false(tp_may_offer(f, m, e, l))

# promise: once the offer holds (the feature on, a single-lane text conversation whose reply ended), only the fit of the opening decides.
# catches: tp_wanted returns False{}, so the feature never runs
law tp_wanted_is_the_fit_once_offered:
  for +n: Nat
  for +p: Nat
  for +c: Nat
  {tp_wanted(True{}, False{}, True{}, 1n, n, p, c) == tp_fits(n, p, c) : Bool}

def tp_wanted_is_the_fit_once_offered(n, p, c):
  {==}

# ============================================================================
# 3. A pending turn prefill: does it start now?
# ============================================================================

# pending: a turn prefill is pending
# same:    the engine holds the model the pending prefill is for
# ready:   the engine is loaded and in the slot (not loading, parked or taken by a request)
# active:  requests running on the engine
# waiting: requests waiting for the card
def tp_starts(pending: Bool, same: Bool, ready: Bool, active: Nat, waiting: Nat) -> Bool:
  Bool.and(pending, Bool.and(same, Bool.and(ready, Bool.and(Nat.is_eq(active, 0n), Nat.is_eq(waiting, 0n)))))

# promise: nothing starts when no turn prefill is pending.
# harm: the engine is taken from the slot for work that does not exist, and a request finds it gone.
# catches: tp_starts drops the pending test, so an idle card starts a prefill with no job
law tp_never_starts_without_a_job:
  for +s: Bool
  for +r: Bool
  for +a: Nat
  for +w: Nat
  {tp_starts(False{}, s, r, a, w) == False{} : Bool}

def tp_never_starts_without_a_job(s, r, a, w):
  {==}

# promise: a turn prefill never starts while a request runs on the engine.
# harm: two users of one engine: the prefill overwrites the rows and the state a running request reads.
# catches: tp_starts drops the active test, so a prefill starts beside a running request
law tp_never_starts_beside_a_request:
  for +p: Bool
  for +s: Bool
  for +r: Bool
  for +a: Nat
  for +w: Nat
  {tp_starts(p, s, r, 1n+a, w) == False{} : Bool}

def tp_never_starts_beside_a_request(p, s, r, a, w):
  tp_and3_false(p, s, r)

# promise: a turn prefill never starts while a request waits for the card.
# harm: background work delays a client that is already waiting.
# catches: tp_starts drops the waiting test, so a prefill starts in front of a waiting request
law tp_never_starts_before_a_waiter:
  for +p: Bool
  for +s: Bool
  for +r: Bool
  for +a: Nat
  for +w: Nat
  {tp_starts(p, s, r, a, 1n+w) == False{} : Bool}

def tp_never_starts_before_a_waiter(p, s, r, a, w):
  tp_and4_false(p, s, r, Nat.is_eq(a, 0n))

# promise: a turn prefill starts only on a ready engine that holds the model it was made for.
# harm: the opening of one model's conversation is prefilled on another model, or on an engine that is loading or parked.
# catches: tp_starts drops the same-model test, so a prefill made for one model runs on another
law tp_starts_on_its_ready_model:
  for +p: Bool
  for +s: Bool
  for +r: Bool
  for +a: Nat
  for +w: Nat
  {Bool.and(tp_starts(p, s, r, a, w), Bool.not(Bool.and(s, r))) == False{} : Bool}

def tp_starts_on_its_ready_model(p, s, r, a, w):
  match p s r:
    case True{} True{} True{}: tp_and1_false(Bool.and(Nat.is_eq(a, 0n), Nat.is_eq(w, 0n)))
    case True{} True{} False{}: {==}
    case True{} False{} True{}: {==}
    case True{} False{} False{}: {==}
    case False{} True{} True{}: {==}
    case False{} True{} False{}: {==}
    case False{} False{} True{}: {==}
    case False{} False{} False{}: {==}

# promise: a pending turn prefill starts once the card is idle on its model.
# catches: tp_starts returns False{}, so a pending prefill never runs
law tp_starts_when_idle:
  {tp_starts(True{}, True{}, True{}, 0n, 0n) == True{} : Bool}

def tp_starts_when_idle():
  {==}
