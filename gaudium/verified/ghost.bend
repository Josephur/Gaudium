# Slice — Verified Ghost Drafts
# Formally specifies and proves the decisions of the opt-in ghost drafts (`--ghost-drafts`): a
# streamed reply that asks for them is shown the drafts a speculative step verifies before the
# step lands, and then which of them the step kept.
#   - Whether a request gets ghost drafts at all (the server offers them, the request asked, and
#     its shape carries them)
#   - Which rows of a step's block are read back and shown: row 0 is the step's anchor (the last
#     token), rows 1.. are its drafts
#   - How the shown drafts split when the step lands: the part that became text, the part that
#     fades
#
# Counts are tokens. `k` = the drafts the step verifies, `cap` = the drafts it may accept (the
# gate's valid rows, else `k`), `room` = the tokens the request may still generate, `blk` = the
# ids the step's block buffer holds (its anchor included). `shown` = the drafts shown,
# `accepted` = the drafts the step accepted, `emitted` = the tokens it handed over (the accepted
# drafts and the bonus token, fewer when the reply ended inside the step).

import Base
import nat_lemmas.bend as L

# ============================================================================
# 1. Who gets ghost drafts
# ============================================================================

# flag:  the server was started with ghost drafts on
# asked: the request asks for them
# fits:  the request's shape carries them (a streamed chat reply of one choice on an engine that
#        reports its launches)
def ghost_on(flag: Bool, asked: Bool, fits: Bool) -> Bool:
  Bool.and(flag, Bool.and(asked, fits))

# promise: a request gets ghost drafts only on a server that offers them and only when it asked, so every other client's stream is unchanged.
# harm: an OpenAI-compatible client that did not ask sees chunks it never asked for.
# catches: ghost_on returns Bool.and(asked, fits), so a request turns ghost drafts on on a server started without --ghost-drafts
law ghost_on_needs_flag_and_ask:
  for +f: Bool
  for +a: Bool
  for +s: Bool
  {Bool.and(ghost_on(f, a, s), Bool.not(Bool.and(f, a))) == False{} : Bool}

def ghost_on_needs_flag_and_ask(f, a, s):
  match f a s:
    case True{} True{} True{}: {==}
    case True{} True{} False{}: {==}
    case True{} False{} True{}: {==}
    case True{} False{} False{}: {==}
    case False{} True{} True{}: {==}
    case False{} True{} False{}: {==}
    case False{} False{} True{}: {==}
    case False{} False{} False{}: {==}

# promise: a request that asks for ghost drafts on a server that offers them gets them exactly when its shape carries them.
# catches: ghost_on returns False{}, so the feature can never be turned on
law ghost_on_when_offered_and_asked:
  for +s: Bool
  {ghost_on(True{}, True{}, s) == s : Bool}

def ghost_on_when_offered_and_asked(s):
  match s:
    case True{}: {==}
    case False{}: {==}

# ============================================================================
# 2. The rows shown
# ============================================================================

# The drafts of a step that are read back and shown: rows 1 ..= ghost_rows(...) of its block. Never
# more than the step verifies, may accept or the request may still generate, and never past the
# block buffer.
def ghost_rows(k: Nat, cap: Nat, room: Nat, blk: Nat) -> Nat:
  Nat.min(Nat.min(k, cap), Nat.min(room, Nat.sub(blk, 1n)))

# promise: the drafts read back stay inside the step's block buffer, after its anchor row.
# harm: the read-back of the step's ids runs past the buffer into another tensor.
# catches: ghost_rows bounds the rows by blk instead of blk - 1 (the anchor row forgotten), reading one id past the block
law ghost_rows_in_block:
  for +k: Nat
  for +c: Nat
  for +r: Nat
  for +b: Nat
  {Nat.is_le(ghost_rows(k, c, r, b), Nat.sub(b, 1n)) == True{} : Bool}

def ghost_rows_in_block(k, c, r, b):
  L.nat_le_trans(ghost_rows(k, c, r, b), Nat.min(r, Nat.sub(b, 1n)), Nat.sub(b, 1n), L.nat_min_le_r(Nat.min(k, c), Nat.min(r, Nat.sub(b, 1n))), L.nat_min_le_r(r, Nat.sub(b, 1n)))

# promise: no ghost is shown for a row the step does not verify.
# catches: ghost_rows drops the width from its minimum (Nat.min(cap, cap)), showing rows past the verify width
law ghost_rows_le_width:
  for +k: Nat
  for +c: Nat
  for +r: Nat
  for +b: Nat
  {Nat.is_le(ghost_rows(k, c, r, b), k) == True{} : Bool}

def ghost_rows_le_width(k, c, r, b):
  L.nat_le_trans(ghost_rows(k, c, r, b), Nat.min(k, c), k, L.nat_min_le_l(Nat.min(k, c), Nat.min(r, Nat.sub(b, 1n))), L.nat_min_le_l(k, c))

# promise: no ghost is shown for a draft the step could not accept (a row the gate left invalid).
# catches: ghost_rows ignores the accept cap (Nat.min(k, k)), showing drafts from rows the gate did not compute
law ghost_rows_le_cap:
  for +k: Nat
  for +c: Nat
  for +r: Nat
  for +b: Nat
  {Nat.is_le(ghost_rows(k, c, r, b), c) == True{} : Bool}

def ghost_rows_le_cap(k, c, r, b):
  L.nat_le_trans(ghost_rows(k, c, r, b), Nat.min(k, c), c, L.nat_min_le_l(Nat.min(k, c), Nat.min(r, Nat.sub(b, 1n))), L.nat_min_le_r(k, c))

# promise: no ghost is shown past the tokens the request may still generate.
# catches: ghost_rows ignores the room (Nat.min(Nat.sub(blk, 1n), Nat.sub(blk, 1n))), showing drafts past max_tokens
law ghost_rows_le_room:
  for +k: Nat
  for +c: Nat
  for +r: Nat
  for +b: Nat
  {Nat.is_le(ghost_rows(k, c, r, b), r) == True{} : Bool}

def ghost_rows_le_room(k, c, r, b):
  L.nat_le_trans(ghost_rows(k, c, r, b), Nat.min(r, Nat.sub(b, 1n)), r, L.nat_min_le_r(Nat.min(k, c), Nat.min(r, Nat.sub(b, 1n))), L.nat_min_le_l(r, Nat.sub(b, 1n)))

# promise: a step that verifies a draft it may accept, with room left and a block that holds a draft row, shows at least one ghost.
# catches: ghost_rows returns 0n, so no ghost is ever shown
law ghost_rows_some:
  for +k: Nat
  for +c: Nat
  for +r: Nat
  for +b: Nat
  {Nat.is_le(1n, ghost_rows(1n+k, 1n+c, 1n+r, 2n+b)) == True{} : Bool}

def ghost_rows_some(k, c, r, b):
  L.nat_le_zero(Nat.min(Nat.min(k, c), Nat.min(r, b)))

# ============================================================================
# 3. The split when the step lands
# ============================================================================

# The shown drafts that became text: accepted by the step and handed over before the reply ended.
def ghost_solid(shown: Nat, accepted: Nat, emitted: Nat) -> Nat:
  Nat.min(shown, Nat.min(accepted, emitted))

# The shown drafts that fade: the rest.
def ghost_faded(+shown: Nat, accepted: Nat, emitted: Nat) -> Nat:
  Nat.sub(shown, ghost_solid(shown, accepted, emitted))

# promise: every shown draft either becomes text or fades, exactly once.
# harm: a ghost stays on screen after its step landed, or text the step did not show is marked.
# catches: ghost_faded returns Nat.sub(shown, accepted), so drafts the reply ended before streaming neither become text nor fade
law ghost_settle_conserves:
  for +s: Nat
  for +a: Nat
  for +e: Nat
  {Nat.add(ghost_faded(s, a, e), ghost_solid(s, a, e)) == s : Nat}

def ghost_settle_conserves(s, a, e):
  L.nat_sub_add_cancel(s, ghost_solid(s, a, e), L.nat_min_le_l(s, Nat.min(a, e)))

# promise: a shown draft becomes text only if the step accepted it.
# catches: ghost_solid returns Nat.min(shown, emitted), counting the bonus token as an accepted draft
law ghost_solid_le_accepted:
  for +s: Nat
  for +a: Nat
  for +e: Nat
  {Nat.is_le(ghost_solid(s, a, e), a) == True{} : Bool}

def ghost_solid_le_accepted(s, a, e):
  L.nat_le_trans(ghost_solid(s, a, e), Nat.min(a, e), a, L.nat_min_le_r(s, Nat.min(a, e)), L.nat_min_le_l(a, e))

# promise: a shown draft becomes text only if the step handed it over (the reply did not end before it).
# catches: ghost_solid returns Nat.min(shown, accepted), marking drafts after an end-of-sequence token as text
law ghost_solid_le_emitted:
  for +s: Nat
  for +a: Nat
  for +e: Nat
  {Nat.is_le(ghost_solid(s, a, e), e) == True{} : Bool}

def ghost_solid_le_emitted(s, a, e):
  L.nat_le_trans(ghost_solid(s, a, e), Nat.min(a, e), e, L.nat_min_le_r(s, Nat.min(a, e)), L.nat_min_le_r(a, e))

# promise: a step that accepted and handed over at least one shown draft turns at least one of them into text.
# catches: ghost_solid is all or nothing (the shown drafts count only when every one was accepted), so a step that kept some of them fades them all
law ghost_solid_some:
  for +s: Nat
  for +a: Nat
  for +e: Nat
  {Nat.is_le(1n, ghost_solid(1n+s, 1n+a, 1n+e)) == True{} : Bool}

def ghost_solid_some(s, a, e):
  L.nat_le_zero(Nat.min(s, Nat.min(a, e)))

# promise: every shown draft that the step accepted and handed over becomes text (the drafts that became text cover all of them).
# harm: the client fades drafts whose text did arrive, and the reply's kept-draft count under-reports the drafter.
# catches: ghost_solid caps the accepted drafts at one when the step did not accept every shown draft, so (shown 4, accepted 3, emitted 4) gives 1 solid and 3 faded instead of 3 and 1
law ghost_solid_covers:
  for +s: Nat
  for +a: Nat
  for +e: Nat
  {Nat.is_le(Nat.min(s, Nat.min(a, e)), ghost_solid(s, a, e)) == True{} : Bool}

def ghost_solid_covers(s, a, e):
  L.nat_le_refl(Nat.min(s, Nat.min(a, e)))

# promise: when the step accepted and handed over every shown draft, none of them fades.
# catches: ghost_faded returns shown, so every ghost fades even when the drafter was right
law ghost_settle_full:
  for +s: Nat
  for +x: Nat
  for +y: Nat
  {ghost_faded(s, Nat.add(s, x), Nat.add(s, y)) == 0n : Nat}

def ghost_settle_full(s, x, y):
  match s:
    case 0n:
      {==}
    case 1n+sp:
      ghost_settle_full(sp, x, y)
