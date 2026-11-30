import Base
import lemmas.bend as G

# A firmware response names the request and exclusive confirmed end it searched.
def ds_history_reply(request: Nat, reply_request: Nat, end: Nat, reply_end: Nat, payload_ok: Bool) -> Bool:
  Bool.and(Nat.is_eq(request, reply_request), Bool.and(Nat.is_eq(end, reply_end), payload_ok))

def history_request_disjoint(r: Bool, ep: Bool) -> {Bool.and(Bool.and(r, ep), Bool.not(r)) == False{} : Bool}:
  match r:
    case False{}: {==}
    case True{}: G.g_bool_and_false_r(ep)

def history_end_disjoint(r: Bool, e: Bool, p: Bool) -> {Bool.and(Bool.and(r, Bool.and(e, p)), Bool.not(e)) == False{} : Bool}:
  match r:
    case False{}: {==}
    case True{}: history_request_disjoint(e, p)

def history_invalid(r: Bool, e: Bool) -> {Bool.and(r, Bool.and(e, False{})) == False{} : Bool}:
  match r:
    case False{}: {==}
    case True{}: G.g_bool_and_false_r(e)

# promise: a reply from another request cannot supply drafts.
# catches: drop the comparison of request and reply_request
law ds_history_other_request:
  for +r: Nat
  for +s: Nat
  for e: Nat
  for f: Nat
  for p: Bool
  {Bool.and(ds_history_reply(r, s, e, f, p), Bool.not(Nat.is_eq(r, s))) == False{} : Bool}

def ds_history_other_request(r, s, e, f, p):
  history_request_disjoint(Nat.is_eq(r, s), Bool.and(Nat.is_eq(e, f), p))

# promise: a reply for another confirmed end cannot supply drafts.
# catches: drop the comparison of end and reply_end
law ds_history_other_end:
  for r: Nat
  for s: Nat
  for +e: Nat
  for +f: Nat
  for p: Bool
  {Bool.and(ds_history_reply(r, s, e, f, p), Bool.not(Nat.is_eq(e, f))) == False{} : Bool}

def ds_history_other_end(r, s, e, f, p):
  history_end_disjoint(Nat.is_eq(r, s), Nat.is_eq(e, f), p)

# promise: a response that fails validation against the masked confirmed history cannot supply drafts.
# catches: drop payload_ok from the conjunction
law ds_history_bad_payload:
  for r: Nat
  for s: Nat
  for e: Nat
  for f: Nat
  {ds_history_reply(r, s, e, f, False{}) == False{} : Bool}

def ds_history_bad_payload(r, s, e, f):
  history_invalid(Nat.is_eq(r, s), Nat.is_eq(e, f))

# promise: a validated continuation for the current request and confirmed end is eligible for verification.
# catches: always refuse a reply
law ds_history_current_reply:
  for +r: Nat
  for +e: Nat
  {ds_history_reply(r, r, e, e, True{}) == True{} : Bool}

def ds_history_current_reply(r, e):
  %Equal.sym(Bool, Nat.is_eq(r, r), True{}, G.g_nat_eq_refl(r)) : {Bool.and(_, Bool.and(Nat.is_eq(e, e), True{})) == True{} : Bool}
  %Equal.sym(Bool, Nat.is_eq(e, e), True{}, G.g_nat_eq_refl(e)) : {Bool.and(_, True{}) == True{} : Bool}
  {==}

# Use an alternate only after its prefix has been confirmed, a primary draft
# missed, and the caller enabled consumption. The caller can decline eligible
# work according to timing, profitability or the experimental control.
def ds_history_follow(bound: Bool, prefix: Bool, accepted: Nat, cap: Nat, enabled: Bool) -> Bool:
  Bool.and(Bool.and(bound, prefix), Bool.and(Nat.is_lt(accepted, cap), enabled))

# promise: an alternate whose root no longer matches cannot supply rows.
# catches: drop bound from the conjunction
law ds_history_follow_bound:
  for p: Bool
  for a: Nat
  for c: Nat
  for e: Bool
  {ds_history_follow(False{}, p, a, c, e) == False{} : Bool}

def ds_history_follow_bound(p, a, c, e): {==}

# promise: a reply whose proposed prefix disagrees with emitted tokens cannot continue.
# catches: ignore prefix and use bound alone
law ds_history_follow_prefix:
  for b: Bool
  for a: Nat
  for c: Nat
  for e: Bool
  {ds_history_follow(b, False{}, a, c, e) == False{} : Bool}

def ds_history_follow_prefix(b, a, c, e):
  match b:
    case False{}: {==}
    case True{}: {==}

# promise: accepting every available primary draft keeps its continuation.
# catches: allow accepted == cap by replacing Nat.is_lt with Nat.is_le
law ds_history_follow_primary:
  for b: Bool
  for +p: Bool
  for +c: Nat
  for x: Nat
  for +e: Bool
  {ds_history_follow(b, p, Nat.add(c, x), c, e) == False{} : Bool}

def ds_history_follow_primary(b, p, c, x, e):
  %Equal.sym(Bool, Nat.is_lt(Nat.add(c, x), c), False{}, G.g_nat_lt_add_r_false(c, x)) : {Bool.and(Bool.and(b, p), Bool.and(_, e)) == False{} : Bool}
  G.g_bool_and_false_r(Bool.and(b, p))

# promise: disabling consumption prevents an alternate from supplying rows.
# catches: ignore enabled and use only bound and the primary miss
law ds_history_follow_disabled:
  for b: Bool
  for p: Bool
  for a: Nat
  for c: Nat
  {ds_history_follow(b, p, a, c, False{}) == False{} : Bool}

def ds_history_follow_disabled(b, p, a, c): history_invalid(Bool.and(b, p), Nat.is_lt(a, c))

# promise: a confirmed alternative can continue after a missed primary draft.
# catches: always refuse every alternate
law ds_history_follow_live:
  for +a: Nat
  for x: Nat
  {ds_history_follow(True{}, True{}, a, Nat.add(a, 1n+x), True{}) == True{} : Bool}

def ds_history_follow_live(a, x):
  %Equal.sym(Bool, Nat.is_lt(a, Nat.add(a, 1n+x)), True{}, G.g_nat_lt_add_succ(a, x)) : {Bool.and(_, True{}) == True{} : Bool}
  {==}
