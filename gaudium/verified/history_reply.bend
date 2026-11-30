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
