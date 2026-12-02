import Base
import nat_lemmas.bend as L
import lemmas.bend as G

# A retained V allocation contains one complete, aligned copy of the graph's
# prepared V tensor for every full attention layer.
# rusty-bends: total
def prefill_v_requested_bytes(+layers: Nat, +layer_bytes: Nat) -> Nat:
  Nat.mul(layers, layer_bytes)

# promise: The requested storage contains exactly as many whole prepared V tensors as the layer bindings require.
# catches: Request a single layer tensor when the model has several attention layers.
law prefill_v_request_covers_layers:
  for +layers: Nat for +layer_bytes: Nat
  {prefill_v_requested_bytes(layers, layer_bytes) == Nat.mul(layer_bytes, layers) : Nat}

def prefill_v_request_covers_layers(layers, layer_bytes):
  L.nat_mul_comm(layers, layer_bytes)

def prefill_v_grant_bytes(+need: Nat, +committed: Nat, +usable: Nat) -> Nat:
  Bool.pick(Nat, Nat.is_le(need, Nat.sub(usable, committed)), need, 0n)

# promise: A tile can use one refresh cursor across all layers because retention is granted for all of them or none.
# catches: Grant the remaining bytes of an incomplete set.
law prefill_v_grant_all_layers_or_none:
  for +need: Nat for +committed: Nat for +usable: Nat
  {Bool.or(Nat.is_eq(prefill_v_grant_bytes(need, committed, usable), 0n), Nat.is_eq(prefill_v_grant_bytes(need, committed, usable), need)) == True{} : Bool}

def pv_grant_whole(+need: Nat, ok: Bool) -> {Bool.or(Nat.is_eq(Bool.pick(Nat, ok, need, 0n), 0n), Nat.is_eq(Bool.pick(Nat, ok, need, 0n), need)) == True{} : Bool}:
  match need ok:
    case 0n True{}: {==}
    case 0n False{}: {==}
    case 1n+p False{}: {==}
    case 1n+p True{}: G.g_nat_eq_refl(p)

def prefill_v_grant_all_layers_or_none(need, committed, usable):
  pv_grant_whole(need, Nat.is_le(need, Nat.sub(usable, committed)))

# promise: Prepared V copies only consume HBM left after all previously committed memory and the device headroom.
# catches: Compare the request with total usable HBM while ignoring existing commitments.
law prefill_v_grant_fits_remainder:
  for +need: Nat for +committed: Nat for +usable: Nat
  {Nat.is_le(prefill_v_grant_bytes(need, committed, usable), Nat.sub(usable, committed)) == True{} : Bool}

def pv_grant_bound(+need: Nat, +room: Nat, ok: Bool, eq: {Nat.is_le(need, room) == ok : Bool}) -> {Nat.is_le(Bool.pick(Nat, ok, need, 0n), room) == True{} : Bool}:
  match ok:
    case True{}: eq
    case False{}: L.nat_le_zero(room)

def prefill_v_grant_fits_remainder(need, committed, usable):
  pv_grant_bound(need, Nat.sub(usable, committed), Nat.is_le(need, Nat.sub(usable, committed)), {==})

# promise: An eligible complete set can consume the exact remaining allowance after earlier commitments.
# catches: Reject a whole set that exactly fits beside previously committed memory.
law prefill_v_grant_exact_fit:
  for +need: Nat for +committed: Nat
  {prefill_v_grant_bytes(need, committed, Nat.add(committed, need)) == need : Nat}

def prefill_v_grant_exact_fit(need, committed):
  %Equal.sym(Nat, Nat.sub(Nat.add(committed, need), committed), need, L.nat_add_sub_cancel_l(committed, need)) : {Bool.pick(Nat, Nat.is_le(need, _), need, 0n) == need : Nat}
  %Equal.sym(Bool, Nat.is_le(need, need), True{}, L.nat_le_refl(need)) : {Bool.pick(Nat, _, need, 0n) == need : Nat}
  {==}
