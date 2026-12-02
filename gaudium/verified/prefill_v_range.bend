import Base
import nat_lemmas.bend as L
import lemmas.bend as G

# The first canonical chunk to refresh. An unretained view and the initial
# tile of a request both rebuild history, including a restored prefix.
def prefill_v_first_chunk(retained: Bool, +pos: Nat, +resume: Nat, +width: Nat) -> Nat:
  Bool.pick(Nat, Bool.and(retained, Nat.is_lt(resume, pos)), Nat.div(pos, width), 0n)

# promise: Shared scratch contains no reusable chunks from another layer.
# catches: Ignore whether the layer owns its V cache.
law prefill_v_shared_refreshes_history:
  for +pos: Nat for +resume: Nat for +width: Nat
  {prefill_v_first_chunk(False{}, pos, resume, width) == 0n : Nat}

def prefill_v_shared_refreshes_history(pos, resume, width):
  {==}

# promise: At or before the request's restored position, the first tile rebuilds all visible history.
# catches: Reuse cached chunks as soon as the position differs from the resume position.
law prefill_v_resume_refreshes_history:
  for retained: Bool for +pos: Nat for +extra: Nat for +width: Nat
  {prefill_v_first_chunk(retained, pos, Nat.add(pos, extra), width) == 0n : Nat}

def prefill_v_resume_refreshes_history(retained, pos, extra, width):
  match retained:
    case False{}: {==}
    case True{}:
      %Equal.sym(Bool, Nat.is_lt(Nat.add(pos, extra), pos), False{}, G.g_nat_lt_add_r_false(pos, extra)) : {Bool.pick(Nat, _, Nat.div(pos, width), 0n) == 0n : Nat}
      {==}

def pv_chunk_bound(+chunk: Nat, keep: Bool) -> {Nat.is_le(Bool.pick(Nat, keep, chunk, 0n), chunk) == True{} : Bool}:
  match keep:
    case True{}: L.nat_le_refl(chunk)
    case False{}: L.nat_le_zero(chunk)

# promise: The refresh includes the chunk containing the first new token, also when it begins in the middle of a chunk.
# catches: Begin at the chunk after the first new token.
law prefill_v_refresh_covers_first_new_token:
  for retained: Bool for +pos: Nat for +resume: Nat for +width: Nat
  {Nat.is_le(prefill_v_first_chunk(retained, pos, resume, width), Nat.div(pos, width)) == True{} : Bool}

def prefill_v_refresh_covers_first_new_token(retained, pos, resume, width):
  pv_chunk_bound(Nat.div(pos, width), Bool.and(retained, Nat.is_lt(resume, pos)))
